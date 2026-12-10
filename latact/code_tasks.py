"""Per-task pieces of the coding agent (latact/code_agent.py): what the policy observes, the task-specific parts of the
system prompt, demo primitives, per-episode statistics and the feedback tables. One TaskSpec per Adroit task."""
import numpy as np

from latact.dmp import DMP, fit_hammer_prims, fit_relocate_prims
from latact.envs import DT, SUCCESS_STEPS
from latact.llm_agent import TASK_TEXT, ball_dropped, fmt_vec, world_positions


def fmt(x, nd=3):
    return fmt_vec(x, nd)


def nrm(x):
    return float(np.linalg.norm(x))


DMP_DOC = [
    "`DMP(n_dims, n_basis=20)`: discrete Dynamic Movement Primitive; with no forcing term it is a smooth, critically "
    "damped point-to-point movement (no overshoot) that takes about T steps.",
    "  .reset(y0, goal=None, T=None)  start a movement from y0 toward goal lasting ~T control steps (defaults: the "
    "demo goal / duration); returns self",
    "  .step(goal=None) -> y   the next target (n_dims,), call once per control step; passing goal moves the goal "
    "online (e.g. track a moving object)",
    "  .done   the nominal duration has elapsed (y is then close to the goal and keeps converging)",
    "  .rollout(y0, goal=None, T=None) -> (T, n_dims)  an open-loop plan",
    "  .y0_demo, .g_demo, .T_demo   demo start / goal / duration of a demo-fitted primitive",
    "`PRIMS` (fresh instances every episode; store the ones you use in mem):",
]

FINGER_DOC = ("Wrist: WRJ1 (deviation), WRJ0 (flexion). Fingers (index FF, middle MF, ring RF, little LF): J3 = spread, "
              "J2/J1/J0 = flexion of the proximal/middle/distal joints (0 = straight, +1.57 = fully curled); LFJ4 cups "
              "the little finger's metacarpal. Thumb: THJ4 rotation (opposition), THJ3..THJ0 flexion/abduction.")


class TaskSpec:
    name = None
    n_act = None
    groups = {}
    n_kin = 0            # leading joints in the kinematics table / typical IK joints
    obj = "object"       # name of the manipulated object (contacts)
    obj_point = "the object's body origin"
    phases = ""
    default_npz = None

    # ---- observation, namespace
    def obs(self, hand, o):
        raise NotImplementedError

    def extra_ns(self):
        return {}

    # ---- prompt
    def task_doc(self, cfg, hand):
        raise NotImplementedError

    def obs_doc(self):
        raise NotImplementedError

    def kin_doc(self, hand, api):
        raise NotImplementedError

    def demo_doc(self, meta, prims, api, T):
        raise NotImplementedError

    extra_names = ""

    # ---- demo primitives
    def fit_prims(self, dc):
        raise NotImplementedError

    # ---- per-episode statistics
    def stats_init(self):
        raise NotImplementedError

    def stats_update(self, st, hand, t, n_c):
        raise NotImplementedError

    def row(self, t, mem, obs, a, hand, n_c):
        raise NotImplementedError

    def end_check(self, env, cfg):
        return None

    def trace_extra(self, hand):
        """Extra per-step columns for the rollout trace."""
        return {}

    def final(self, hand, st, goal, cfg):
        """Extra result fields + success."""
        return dict(success=bool(goal > SUCCESS_STEPS[self.name]))

    table_header = ""

    def table_row(self, r):
        raise NotImplementedError

    def traj_header(self, r):
        raise NotImplementedError

    def traj_row(self, x):
        raise NotImplementedError

    # ---- shared helpers
    def kin_table(self, hand):
        p0 = hand.palm_fk(np.zeros(self.n_act))
        lines = [f"With all {self.n_act} joints at 0 the palm is at {fmt(p0)}."]
        for j in range(self.n_kin):
            e = np.zeros(self.n_act)
            e[j] = 0.1 if hand.slide[j] else 0.25
            lines.append(f"  {hand.names[j]} = {e[j]:+.2f} (others 0) moves the palm by {fmt(hand.palm_fk(e) - p0)}")
        return "\n".join(lines)


# ====================================================================================================== relocate
class Relocate(TaskSpec):
    name, n_act, n_kin, obj = "relocate", 30, 6, "ball"
    obj_point = "the ball centre"
    groups = {"arm_xyz": (0, 3), "arm_rot": (3, 6), "wrist": (6, 8), "index": (8, 12), "middle": (12, 16),
              "ring": (16, 20), "little": (20, 25), "thumb": (25, 30)}
    # world offset of the palm (dx, dy, dz) -> arm slide joint change (ARTx, ARTy, ARTz), at fixed arm rotations
    WORLD_TO_SLIDE = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
    phases = "approach, grasp, lift, carry, hold"
    default_npz = "hf://theOman/CSC2626_Project/Owen_checkpoints/data/relocate_human.npz"
    extra_names = "WORLD_TO_SLIDE, "

    def obs(self, hand, o):
        w = world_positions(self.name, hand.u)
        palm, ball, tgt = (w[k].astype(float) for k in ("palm", "ball", "target"))
        return dict(palm=palm, ball=ball, target=tgt, qpos=o["policy"][:30].astype(float).copy(),
                    qvel=hand.u.data.qvel[:30].copy(), palm_minus_ball=palm - ball, palm_minus_target=palm - tgt,
                    ball_minus_target=ball - tgt)

    def extra_ns(self):
        return {"WORLD_TO_SLIDE": self.WORLD_TO_SLIDE.copy()}

    def task_doc(self, cfg, hand):
        T = cfg["env"]["episode_steps"]
        return [TASK_TEXT[self.name],
                f"An episode lasts {T} control steps ({T * DT:.1f} s, dt = {DT} s) and ends early, as a failure, if the "
                "ball falls off the table. The episode succeeds if the ball centre is within 0.1 m of the target centre "
                f"for more than {SUCCESS_STEPS[self.name]} steps (they need not be consecutive). Every episode "
                "randomizes the ball position (x in [-0.15, 0.15], y in [-0.15, 0.3], on the table) and the target "
                "(x, y in [-0.2, 0.2], z in [0.15, 0.35]). Ball radius ~0.035 m; table top at z = 0 (ball centre rests "
                "at z = 0.035). World frame: x, y horizontal, z up."]

    def obs_doc(self):
        return ["  obs['palm']    (3,) world xyz of the palm grasp point (between palm and fingers), m",
                "  obs['ball']    (3,) world xyz of the ball centre",
                "  obs['target']  (3,) world xyz of the target centre",
                "  obs['qpos']    (30,) hand joint positions (rad; arm slides in m), in the actuator order below",
                "  obs['qvel']    (30,) hand joint velocities",
                "  obs['palm_minus_ball'], obs['palm_minus_target'], obs['ball_minus_target']  (3,) differences"]

    servo_doc = ("the finger servos are weak, gain 1 Nm/rad: a finger blocked by the ball presses with torque ~ "
                 "target - angle, so close the targets past the ball to squeeze")
    no_gc_doc = " There is no gravity compensation: the vertical slide ARTy sags under the arm's weight."

    def kin_doc(self, hand, api):
        s = ["Groups: " + ", ".join(f"{k}={a}:{b}" for k, (a, b) in self.groups.items()) + ". Arm: ARTx/ARTy/ARTz "
             "slide the whole hand, ARRx/ARRy/ARRz rotate it about a shoulder pivot at world (0, -0.7, 0.2) (the hand "
             "reaches toward +y). " + FINGER_DOC,
             "", "## Arm kinematics", self.kin_table(hand),
             "The slides alone keep the palm above z = 0.15: to reach the ball on the table the hand must also pitch "
             "down with ARRx. At fixed rotations, a palm offset (dx, dy, dz) needs a slide change "
             "(ARTx, ARTy, ARTz) = (-dx, dz, dy) (= WORLD_TO_SLIDE @ offset)."]
        if api.get("fk", True):
            s.append("`palm_fk(q)`: forward kinematics: world xyz of the palm for arm joints q (6,) (or all 30 joints), "
                     "e.g. to solve for the arm pose that puts the palm at a desired point (iterative / numerical IK; it "
                     "is cheap enough to call many times per step).")
        return s

    def demo_doc(self, m, prims, api, T):
        s = ["## Human demonstrations (25 teleoperated relocate demos, averages)",
             f"Pre-grasp (0.6 s before the ball lifts): palm - ball = {fmt(m['pregrasp_palm_minus_ball'])}, arm joints "
             f"{fmt(m['pregrasp_arm'])}; at lift-off: palm - ball = {fmt(m['grasp_palm_minus_ball'])}, arm joints "
             f"{fmt(m['grasp_arm'])}. The humans bring the palm next to the ball, close all fingers and the "
             f"thumb around it over ~0.6 s, then lift and carry (~{m['carry_steps'] * DT:.1f} s to the target)."]
        if api.get("dmp", True):
            g, c = DMP.from_state(prims["grasp"]), DMP.from_state(prims["carry"])
            s += ["", "## Motion primitives (optional helpers)", *DMP_DOC,
                  f"  PRIMS['grasp']: 24-D, actuators 6:30 (wrist, fingers, thumb): the human finger-closing motion "
                  f"(position TARGETS) over the {g.T_demo} steps before the ball lifts, averaged over the demos. "
                  f"y0_demo (open) = {fmt(g.y0_demo, 2)}; g_demo (closed) = {fmt(g.g_demo, 2)}.",
                  f"  PRIMS['carry']: 6-D, the arm joints 0:6 from lift-off to the target ({c.T_demo} steps in the "
                  "demos); reset(y0=current arm joints, goal=your arm goal) to retarget it.",
                  "`PRIM_META`: the demo statistics above as arrays (pregrasp_palm_minus_ball, pregrasp_arm, "
                  "pregrasp_fingers, grasp_palm_minus_ball, grasp_arm, carry_steps).",
                  "You may use these, adapt them, or ignore them."]
        return s

    def fit_prims(self, dc):
        return fit_relocate_prims(dc["npz"], dc.get("cache_dir"), dc.get("episodes"), dc.get("grasp_window", 60))

    def stats_init(self):
        return dict(min_palm_ball=9.0, max_ball_z=0.0, min_ball_target=9.0, lift_t=None, max_contacts=0,
                    first_goal_t=None)

    def stats_update(self, st, hand, t, n_c):
        w = world_positions(self.name, hand.u)
        st["min_palm_ball"] = min(st["min_palm_ball"], nrm(w["palm"] - w["ball"]))
        st["max_ball_z"] = max(st["max_ball_z"], float(w["ball"][2]))
        st["min_ball_target"] = min(st["min_ball_target"], nrm(w["ball"] - w["target"]))
        st["max_contacts"] = max(st["max_contacts"], n_c)
        if st["lift_t"] is None and w["ball"][2] > 0.06:
            st["lift_t"] = t

    def row(self, t, mem, obs, a, hand, n_c):
        return dict(t=t, phase=str(mem.get("phase", ""))[:24], palm=obs["palm"], ball=obs["ball"],
                    d_pb=nrm(obs["palm_minus_ball"]), d_bt=nrm(obs["ball_minus_target"]),
                    q_arm=obs["qpos"][:6], cmd_arm=hand.from_action(a)[:6],
                    fingers=float(obs["qpos"][8:25].mean()), thumb=obs["qpos"][25:30], contacts=n_c)

    def end_check(self, env, cfg):
        return "ball fell off the table" if ball_dropped(self.name, env, cfg["env"]) else None

    def final(self, hand, st, goal, cfg):
        w = world_positions(self.name, hand.u)
        return dict(success=bool(goal > SUCCESS_STEPS[self.name]), final_ball_target=nrm(w["ball"] - w["target"]),
                    target=w["target"].tolist())

    table_header = ("seed | success | goal steps | end | min |palm-ball| | max ball z | lift t | min |ball-target| | "
                    "final |ball-target| | max hand-ball contacts")

    def table_row(self, r):
        g = lambda k: r.get(k, float("nan"))
        return (f"{r['seed']} | {int(r['success'])} | {r['goal_steps']} | {r['end']} | {g('min_palm_ball'):.3f} | "
                f"{g('max_ball_z'):.3f} | {r.get('lift_t')} | {g('min_ball_target'):.3f} | "
                f"{g('final_ball_target'):.3f} | {r.get('max_contacts', 0)}")

    def traj_header(self, r):
        return (f"Episode seed {r['seed']} (target {fmt(r['target'])}): t | phase | palm | ball | |palm-ball| | "
                "|ball-target| | arm q | arm cmd (targets) | mean finger flex | thumb q | contacts")

    def traj_row(self, x):
        return (f"{x['t']:3d} | {x['phase']} | {fmt(x['palm'])} | {fmt(x['ball'])} | {x['d_pb']:.3f} | "
                f"{x['d_bt']:.3f} | {fmt(x['q_arm'], 2)} | {fmt(x['cmd_arm'], 2)} | {x['fingers']:.2f} | "
                f"{fmt(x['thumb'], 2)} | {x['contacts']}")


# ======================================================================================================== hammer
class Hammer(TaskSpec):
    name, n_act, n_kin, obj = "hammer", 26, 4, "hammer"
    obj_point = "obs['hammer'], the handle centre"
    groups = {"arm_rot": (0, 2), "wrist": (2, 4), "index": (4, 8), "middle": (8, 12), "ring": (12, 16),
              "little": (16, 21), "thumb": (21, 26)}
    phases = "reach, grasp, lift, swing / strike, drive the nail in"
    default_npz = "data/hammer_human.npz"
    DRIVEN = 0.081       # nail depth at which the nail head is within 1 cm of its goal (env success)

    def sites(self, u):
        d = u.data
        return dict(palm=d.site_xpos[u.S_grasp_site_id].astype(float).copy(),
                    hammer=d.xpos[u.obj_body_id].astype(float).copy(),
                    head=d.site_xpos[u.tool_site_id].astype(float).copy(),
                    nail=d.site_xpos[u.target_obj_site_id].astype(float).copy(),
                    nail_goal=d.site_xpos[u.goal_site_id].astype(float).copy())

    def obs(self, hand, o):
        u = hand.u
        w = self.sites(u)
        std = o["policy"]
        return dict(**w, hammer_rot=u.data.xmat[u.obj_body_id].reshape(3, 3).astype(float).copy(),
                    hammer_vel=u.data.qvel[-6:].astype(float).copy(),
                    nail_depth=float(u.data.qpos[26]), nail_impact=float(std[45]),
                    qpos=std[:26].astype(float).copy(), qvel=u.data.qvel[:26].astype(float).copy(),
                    palm_minus_hammer=w["palm"] - w["hammer"], head_minus_nail=w["head"] - w["nail"])

    def task_doc(self, cfg, hand):
        T = cfg["env"]["episode_steps"]
        u = hand.u
        w = self.sites(u)
        axis = (w["nail_goal"] - w["nail"]) / nrm(w["nail_goal"] - w["nail"])
        s = ["A simulated Adroit robot hand (26 actuators: 2 arm rotations, 2 wrist and 22 finger/thumb joints; the "
             "arm cannot translate) is above a table. A hammer lies on the table under the palm, and an upright board "
             "with a nail stands beside it. Pick up the hammer and strike the nail with the hammer head until it is "
             "driven into the board.",
             f"An episode lasts {T} control steps ({T * DT:.1f} s, dt = {DT} s). The nail slides along its axis from "
             f"depth 0 (sticking out) to 0.09 m (flush); the episode succeeds if the nail is driven in to depth > "
             f"{self.DRIVEN} (nail head within 1 cm of its goal) for more than {SUCCESS_STEPS[self.name]} steps (need not "
             "be consecutive; the nail stays where it was pushed). "
             + ("You must use the hammer: an episode in which any part of the hand touches the nail counts as a failure. "
                if cfg["env"].get("require_tool", True) else "")
             + "World frame: x, y horizontal, z up; table top at z = 0.",
             "Scene at the start of every episode (identical in every episode except the board height):",
             f"  palm {fmt(w['palm'])}; hammer handle centre {fmt(w['hammer'])}; hammer head (striking face, "
             f"obs['head']) {fmt(w['head'])}",
             f"  The hammer (0.25 kg) lies along the x axis: handle (radius 0.025, length 0.1) under the palm, a neck "
             f"toward -x and the head at its -x end. Its rotation matrix (obs['hammer_rot'], columns = hammer axes in "
             f"world) starts at {fmt(u.data.xmat[u.obj_body_id], 2)}.",
             f"  nail head {fmt(w['nail'])} at this seed's board height; its goal (flush) {fmt(w['nail_goal'])}: the nail "
             f"must be pushed {nrm(w['nail_goal'] - w['nail']):.3f} m along the direction {fmt(axis)}. Every episode "
             "randomizes only the board height: the nail head's z is uniform in [0.1, 0.25] (x, y never change)."]
        return s

    def obs_doc(self):
        return ["  obs['palm']       (3,) world xyz of the palm grasp point (between palm and fingers), m",
                "  obs['hammer']     (3,) world xyz of the hammer body (handle centre)",
                "  obs['hammer_rot'] (3, 3) hammer orientation (columns = hammer axes in world)",
                "  obs['hammer_vel'] (6,) hammer linear + angular velocity",
                "  obs['head']       (3,) world xyz of the hammer head's striking point",
                "  obs['nail']       (3,) world xyz of the nail head;  obs['nail_goal'] (3,) where it ends when flush",
                f"  obs['nail_depth'] float, 0 .. 0.09 m (success needs > {self.DRIVEN});  obs['nail_impact'] 0..1 "
                "impact sensor on the nail",
                "  obs['qpos']       (26,) hand joint positions (rad), in the actuator order below",
                "  obs['qvel']       (26,) hand joint velocities",
                "  obs['palm_minus_hammer'], obs['head_minus_nail']  (3,) differences"]

    servo_doc = ("the finger servos are weak, gain 1 Nm/rad: a finger blocked by the handle presses with torque ~ "
                 "target - angle, so close the targets past the handle to hold the hammer firmly")
    no_gc_doc = " There is no gravity compensation: the arm rotations sag under the arm's weight."

    def kin_doc(self, hand, api):
        s = ["Groups: " + ", ".join(f"{k}={a}:{b}" for k, (a, b) in self.groups.items()) + ". Arm: ARRx / ARRy "
             "rotate the forearm about a fixed shoulder pivot at world (0, -0.7, 0.2) (the hand reaches toward +y). "
             + FINGER_DOC,
             "", "## Arm and wrist kinematics", self.kin_table(hand)]
        if api.get("fk", True):
            s.append("`palm_fk(q)`: forward kinematics: world xyz of the palm for the leading joints q (e.g. arm + wrist "
                     "q[:4]) with the other joints as they are now, e.g. for numerical IK; cheap enough to call many "
                     "times per step. It does not tell you where the hammer head is: that depends on the grasp, so use "
                     "obs['head'].")
        return s

    def demo_doc(self, m, prims, api, T):
        tab = "\n".join(f"  {r['nail_z']:.3f} | {r['lift_t']} | {r['impact_t']} | {fmt(r['impact_q'], 2)} | "
                        f"{r['max_depth']:.3f} | {r['steps_driven']}" for r in m["table"])
        n_ok = sum(r["steps_driven"] > SUCCESS_STEPS[self.name] for r in m["table"])
        s = [f"## Human demonstrations ({m['n_demos']} teleoperated hammer demos)",
             f"Averages: {m['grasp_window'] * DT:.1f} s before the hammer lifts (grasp start) the arm + wrist joints (q[:4]) are {fmt(m['pregrasp_q'])} and "
             f"palm - hammer = {fmt(m['pregrasp_palm_minus_hammer'])}; at lift-off q[:4] = {fmt(m['grasp_q'])}; at the "
             f"first impact q[:4] = {fmt(m['impact_q'])}, palm at {fmt(m['impact_palm'])}. The humans pitch the hand "
             "down (ARRx > 0, wrist WRJ1 > 0), wrap the fingers and thumb around the handle, lift, then swing the head "
             "into the nail by rotating the arm (ARRy < 0) and flexing the wrist (WRJ0 < 0), and keep pushing / "
             f"striking. They are slow: lift at t ~ {m['lift_t']:.0f}, first impact at t ~ {m['impact_t']:.0f} (your "
             f"episode is {T} steps), and only {n_ok} of {m['n_demos']} drive the nail fully in within their (longer) "
             "episodes, so do better than them.",
             "Per demo: nail z | lift t | first impact t | arm + wrist q at impact | max nail depth | steps driven in",
             tab]
        if api.get("dmp", True):
            s += ["", "## Motion primitives (optional helpers)", *DMP_DOC]
            if "reach" in prims:
                r = DMP.from_state(prims["reach"])
                s.append(f"  PRIMS['reach']: 4-D, arm + wrist joints 0:4 from rest to the pre-grasp pose ({r.T_demo} steps "
                         f"in the demos; g_demo = {fmt(r.g_demo, 2)}).")
            g = DMP.from_state(prims["grasp"])
            s.append(f"  PRIMS['grasp']: 22-D, actuators 4:26 (fingers, thumb): the human finger-closing motion "
                     f"(position TARGETS) over the {g.T_demo} steps before the hammer lifts. y0_demo = "
                     f"{fmt(g.y0_demo, 2)}; g_demo (closed) = {fmt(g.g_demo, 2)}.")
            if "swing" in prims:
                w = DMP.from_state(prims["swing"])
                s.append(f"  PRIMS['swing']: 4-D, arm + wrist joints 0:4 from lift-off to just after the first impact "
                         f"({w.T_demo} steps in the demos; g_demo = {fmt(w.g_demo, 2)}); reset(y0=current q[:4], "
                         "goal=your strike pose, T=...) to retarget / speed it up.")
            s += ["`PRIM_META`: the demo statistics above as arrays (pregrasp_q, pregrasp_palm_minus_hammer, grasp_q, "
                  "impact_q, impact_palm, lift_t, impact_t, swing_steps) and PRIM_META['table'] (the per-demo rows as "
                  "dicts).", "You may use these, adapt them, or ignore them."]
        return s

    def fit_prims(self, dc):
        return fit_hammer_prims(dc["npz"], dc.get("cache_dir"), dc.get("episodes"), dc.get("grasp_window", 60))

    def stats_init(self):
        return dict(min_palm_hammer=9.0, max_hammer_z=0.0, lift_t=None, min_head_nail=9.0, first_impact_t=None,
                    max_depth=0.0, first_driven_t=None, max_contacts=0, hand_nail_steps=0)

    def stats_update(self, st, hand, t, n_c):
        u = hand.u
        w = self.sites(u)
        depth = float(u.data.qpos[26])
        st["min_palm_hammer"] = min(st["min_palm_hammer"], nrm(w["palm"] - w["hammer"]))
        st["max_hammer_z"] = max(st["max_hammer_z"], float(w["hammer"][2]))
        st["min_head_nail"] = min(st["min_head_nail"], nrm(w["head"] - w["nail"]))
        st["max_depth"] = max(st["max_depth"], depth)
        st["max_contacts"] = max(st["max_contacts"], n_c)
        if st["lift_t"] is None and w["hammer"][2] > 0.06:
            st["lift_t"] = t
        if st["first_impact_t"] is None and u.data.sensordata[u._model_names.sensor_name2id["S_nail"]] > 0:
            st["first_impact_t"] = t
        if st["first_driven_t"] is None and depth > self.DRIVEN:
            st["first_driven_t"] = t
        st["hand_nail_steps"] += int(hand.touching(u.model.body("nail").id) > 0)

    def row(self, t, mem, obs, a, hand, n_c):
        return dict(t=t, phase=str(mem.get("phase", ""))[:24], palm=obs["palm"], hammer=obs["hammer"],
                    head=obs["head"], d_ph=nrm(obs["palm_minus_hammer"]), d_hn=nrm(obs["head_minus_nail"]),
                    depth=obs["nail_depth"], q=obs["qpos"][:4], cmd=hand.from_action(a)[:4],
                    fingers=float(obs["qpos"][4:21].mean()), thumb=obs["qpos"][21:26], contacts=n_c)

    def trace_extra(self, hand):
        return {"hand_nail": float(hand.touching(hand.u.model.body("nail").id))}

    def final(self, hand, st, goal, cfg):
        req = cfg["env"].get("require_tool", True)
        ok = goal > SUCCESS_STEPS[self.name] and not (req and st["hand_nail_steps"] > 0)
        return dict(success=bool(ok), final_depth=float(hand.u.data.qpos[26]),
                    nail_z=float(hand.u.data.site_xpos[hand.u.target_obj_site_id][2]))

    table_header = ("seed | success | goal steps (nail driven) | end | nail z | min |palm-hammer| | max hammer z | lift t | "
                    "min |head-nail| | first impact t | max depth | first driven t | final depth | max hand-hammer "
                    "contacts | steps hand touched nail")

    def table_row(self, r):
        g = lambda k: r.get(k, float("nan"))
        return (f"{r['seed']} | {int(r['success'])} | {r['goal_steps']} | {r['end']} | {g('nail_z'):.3f} | "
                f"{g('min_palm_hammer'):.3f} | {g('max_hammer_z'):.3f} | {r.get('lift_t')} | {g('min_head_nail'):.3f} | "
                f"{r.get('first_impact_t')} | {g('max_depth'):.3f} | {r.get('first_driven_t')} | {g('final_depth'):.3f} | "
                f"{r.get('max_contacts', 0)} | {r.get('hand_nail_steps', 0)}")

    def traj_header(self, r):
        return (f"Episode seed {r['seed']} (nail z {r.get('nail_z', float('nan')):.3f}): t | phase | palm | hammer | "
                "head | |palm-hammer| | |head-nail| | nail depth | arm+wrist q | arm+wrist cmd (targets) | mean finger "
                "flex | thumb q | hand-hammer contacts")

    def traj_row(self, x):
        return (f"{x['t']:3d} | {x['phase']} | {fmt(x['palm'])} | {fmt(x['hammer'])} | {fmt(x['head'])} | "
                f"{x['d_ph']:.3f} | {x['d_hn']:.3f} | {x['depth']:.3f} | {fmt(x['q'], 2)} | {fmt(x['cmd'], 2)} | "
                f"{x['fingers']:.2f} | {fmt(x['thumb'], 2)} | {x['contacts']}")


# ========================================================================================================== door
class Door(TaskSpec):
    name, n_act, n_kin, obj = "door", 28, 4, "handle"
    obj_point = "obs['handle'], the handle site"
    groups = {"arm": (0, 4), "wrist": (4, 6), "index": (6, 10), "middle": (10, 14), "ring": (14, 18),
              "little": (18, 23), "thumb": (23, 28)}
    phases = "reach the handle, grasp, press the latch down, pull the door open, hold it open"
    default_npz = "data/door_human.npz"
    OPEN = 1.35          # env success: hinge angle above this

    def sites(self, u):
        d = u.data
        return dict(palm=d.site_xpos[u.grasp_site_id].astype(float).copy(),
                    handle=d.site_xpos[u.handle_site_id].astype(float).copy())

    def obs(self, hand, o):
        u = hand.u
        w = self.sites(u)
        return dict(**w, latch=float(u.data.qpos[-1]), hinge=float(u.data.qpos[u.door_hinge_addrs]),
                    qpos=u.data.qpos[:28].astype(float).copy(), qvel=u.data.qvel[:28].astype(float).copy(),
                    palm_minus_handle=w["palm"] - w["handle"])

    def task_doc(self, cfg, hand):
        T = cfg["env"]["episode_steps"]
        w = self.sites(hand.u)
        return [TASK_TEXT["door"],
                f"An episode lasts {T} control steps ({T * DT:.1f} s, dt = {DT} s). The episode succeeds if the door hinge "
                f"angle is above {self.OPEN} rad for more than {SUCCESS_STEPS[self.name]} steps (need not be consecutive). "
                "The latch must first be turned (handle pressed down, latch angle > ~1.0-1.5 rad) before the door can "
                "swing; the door opens toward the hand: pulling it open moves the handle toward -y and +x (hinge 0.5 rad: "
                "handle moved by about (+0.11, -0.13, 0)). Every episode randomizes the door position (the whole door "
                "frame moves by several cm in x, y, z). World frame: x, y horizontal, z up.",
                f"At this seed's start: palm {fmt(w['palm'])}, handle {fmt(w['handle'])}."]

    def obs_doc(self):
        return ["  obs['palm']    (3,) world xyz of the palm grasp point, m",
                "  obs['handle']  (3,) world xyz of the door handle",
                "  obs['latch']   float, latch angle (rad; 0 = latched)",
                f"  obs['hinge']   float, door hinge angle (rad; 0 = closed, success needs > {self.OPEN})",
                "  obs['qpos']    (28,) hand joint positions (rad; ARTz slide in m), in the actuator order below",
                "  obs['qvel']    (28,) hand joint velocities",
                "  obs['palm_minus_handle']  (3,) difference"]

    servo_doc = ("the finger servos are weak, gain 1 Nm/rad: close the targets past the handle to hold it firmly")
    no_gc_doc = " There is no gravity compensation."

    def kin_doc(self, hand, api):
        s = ["Groups: " + ", ".join(f"{k}={a}:{b}" for k, (a, b) in self.groups.items()) + ". Arm: ARTz slides the "
             "hand toward / away from the door, ARRx / ARRy / ARRz rotate the forearm. " + FINGER_DOC,
             "", "## Arm kinematics", self.kin_table(hand)]
        if api.get("fk", True):
            s.append("`palm_fk(q)`: forward kinematics: world xyz of the palm for the leading joints q with the other "
                     "joints as they are now; cheap enough to call many times per step.")
        return s

    def demo_doc(self, m, prims, api, T):
        tab = "\n".join(f"  {r['latch_t']} | {r['unlatch_t']} | {r['open_t']} | {r['len']} | {r['max_hinge']:.2f} | "
                        f"{r['steps_open']}" for r in m["table"])
        return [f"## Human demonstrations ({m['n_demos']} teleoperated door demos)",
                f"Averages: {m['window'] * DT:.1f} s before the latch starts turning (grasp start) palm - handle = "
                f"{fmt(m['pregrasp_palm_minus_handle'])} and the arm rotations + wrist (ARRx, ARRy, ARRz, WRJ1, WRJ0) are "
                f"{fmt(m['pregrasp_arm'])}; when the latch starts turning palm - handle = "
                f"{fmt(m['grasp_palm_minus_handle'])}, arm + wrist {fmt(m['grasp_arm'])}. The humans bring the palm to "
                "the handle, wrap the fingers around it, press it down (latch angle rises to ~1.5-1.8 rad) and pull the "
                f"door open. Median times: latch starts turning at t ~ {m['latch_t']:.0f}, latch > 1.0 at t ~ "
                f"{m['unlatch_t']:.0f}, hinge > {self.OPEN} at t ~ {m['open_t']:.0f} ({m['n_open']} of {m['n_demos']} "
                "demos get the door past 1.35 rad within their episodes).",
                "Per demo: latch starts turning t | latch > 1.0 t | hinge > 1.35 t | demo length | max hinge | steps open "
                "(> 1.35)",
                tab]

    def fit_prims(self, dc):
        """No primitives for door; demo statistics from the std observations (hand joints 1..27, latch 27, hinge 28,
        palm 29:32, handle 32:35)."""
        from latact.llm_agent import resolve

        d = np.load(resolve(dc["npz"], dc.get("cache_dir")))
        O, ep = d["feat_std"].astype(float), d["episode"]
        W = dc.get("grasp_window", 60)
        first = lambda x: int(np.argmax(x)) if x.any() else None
        rows, pre_d, pre_q, g_d, g_q = [], [], [], [], []
        for k in np.unique(ep)[: dc.get("episodes") or None]:
            o = O[ep == k]
            ev = first(o[:, 27] > 0.1)
            if ev is None:
                continue
            i = max(ev - W, 0)
            pre_d.append(o[i, 29:32] - o[i, 32:35])
            pre_q.append(o[i, 0:5])
            g_d.append(o[ev, 29:32] - o[ev, 32:35])
            g_q.append(o[ev, 0:5])
            rows.append(dict(latch_t=ev, unlatch_t=first(o[:, 27] > 1.0), open_t=first(o[:, 28] > self.OPEN),
                             len=len(o), max_hinge=float(o[:, 28].max()), steps_open=int((o[:, 28] > self.OPEN).sum())))
        med = lambda key: float(np.median([r[key] for r in rows if r[key] is not None] or [np.nan]))
        meta = dict(n_demos=len(rows), window=W, pregrasp_palm_minus_handle=np.mean(pre_d, 0),
                    pregrasp_arm=np.mean(pre_q, 0), grasp_palm_minus_handle=np.mean(g_d, 0), grasp_arm=np.mean(g_q, 0),
                    latch_t=med("latch_t"), unlatch_t=med("unlatch_t"), open_t=med("open_t"),
                    n_open=sum(r["open_t"] is not None for r in rows), table=rows)
        return {}, meta

    def stats_init(self):
        return dict(min_palm_handle=9.0, max_latch=0.0, max_hinge=0.0, unlatch_t=None, open_t=None, max_contacts=0)

    def stats_update(self, st, hand, t, n_c):
        u = hand.u
        w = self.sites(u)
        latch, hinge = float(u.data.qpos[-1]), float(u.data.qpos[u.door_hinge_addrs])
        st["min_palm_handle"] = min(st["min_palm_handle"], nrm(w["palm"] - w["handle"]))
        st["max_latch"] = max(st["max_latch"], latch)
        st["max_hinge"] = max(st["max_hinge"], hinge)
        st["max_contacts"] = max(st["max_contacts"], n_c)
        if st["unlatch_t"] is None and latch > 1.0:
            st["unlatch_t"] = t
        if st["open_t"] is None and hinge > self.OPEN:
            st["open_t"] = t

    def row(self, t, mem, obs, a, hand, n_c):
        return dict(t=t, phase=str(mem.get("phase", ""))[:24], palm=obs["palm"], handle=obs["handle"],
                    d=nrm(obs["palm_minus_handle"]), latch=obs["latch"], hinge=obs["hinge"], q=obs["qpos"][:4],
                    cmd=hand.from_action(a)[:4], fingers=float(obs["qpos"][6:23].mean()), contacts=n_c)

    def final(self, hand, st, goal, cfg):
        u = hand.u
        return dict(success=bool(goal > SUCCESS_STEPS[self.name]), final_hinge=float(u.data.qpos[u.door_hinge_addrs]),
                    final_latch=float(u.data.qpos[-1]))

    table_header = ("seed | success | goal steps (open) | end | min |palm-handle| | max latch | unlatch t (>1.0) | "
                    "max hinge | open t (>1.35) | final hinge | max hand-door contacts")

    def table_row(self, r):
        g = lambda k: r.get(k, float("nan"))
        return (f"{r['seed']} | {int(r['success'])} | {r['goal_steps']} | {r['end']} | {g('min_palm_handle'):.3f} | "
                f"{g('max_latch'):.2f} | {r.get('unlatch_t')} | {g('max_hinge'):.2f} | {r.get('open_t')} | "
                f"{g('final_hinge'):.2f} | {r.get('max_contacts', 0)}")

    def traj_header(self, r):
        return (f"Episode seed {r['seed']}: t | phase | palm | handle | |palm-handle| | latch | hinge | arm q | "
                "arm cmd (targets) | mean finger flex | hand-door contacts")

    def traj_row(self, x):
        return (f"{x['t']:3d} | {x['phase']} | {fmt(x['palm'])} | {fmt(x['handle'])} | {x['d']:.3f} | "
                f"{x['latch']:.2f} | {x['hinge']:.2f} | {fmt(x['q'], 2)} | {fmt(x['cmd'], 2)} | {x['fingers']:.2f} | "
                f"{x['contacts']}")


TASKS = {"relocate": Relocate(), "hammer": Hammer(), "door": Door()}
