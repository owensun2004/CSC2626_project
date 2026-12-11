"""Coding agent (code as policy) for Adroit Relocate and Hammer: an LLM writes a Python policy that directly commands
every actuator of the hand (arm, wrist, fingers, thumb; 30 for relocate, 26 for hammer), with no action decoder.

The policy is  def policy(obs, t, mem) -> np.ndarray (n_act,)  (normalized actions in [-1, 1]); obs holds the world
positions of the palm (hand grasp point) and the task objects (relocate: ball, target; hammer: hammer, its head, the
nail and its goal, nail depth) and the hand proprioception (joint angles + velocities). Helpers are injected into the
policy's namespace: to_action (joint-angle targets in rad -> normalized action, inverting the actuators' PD steady
state, with gravity compensation on the arm / wrist), palm_fk (palm forward kinematics) and, with policy_api.dmp, a
DMP library plus primitives fit to the human demos (latact/dmp.py). Task-specific parts live in latact/code_tasks.py.

Loop: the LLM writes the policy -> it runs closed-loop on `train_episodes` seeds (in subprocesses, with a timeout)
-> success rate, per-episode statistics, error tracebacks and a subsampled trajectory go back to the LLM, which
revises the code; `iterations` times. The best iteration's code is then scored on `test_episodes` held-out seeds.
Backends (same as latact/llm_agent.py): claude (API), claude_code (`claude -p`), codex (`codex exec`), file (you or
another agent answer <out>/pending/call_XXX.answer.{json,py}).

  python -m latact.code_agent --config latact/configs/code_agent.yaml [--set env.task=hammer policy_api.dmp=false]
  python -m latact.code_agent --eval_only runs_code/<run>/best_policy.py      # re-score a saved policy, no LLM
  python -m latact.code_agent --resume runs_code/<run>                         # continue an interrupted run
Writes <out>/{config.yaml, system_prompt.txt, summary.json, best_policy.py, test_eval.json, videos/} and per
iteration iter_XX/{prompt.txt, answer.json, policy.py, eval.json}.
NOTE: the generated code runs unsandboxed in a child process (a timeout and crash isolation, not a security boundary).
"""
import argparse
import copy
from contextlib import suppress as _suppress
import json
import math
import multiprocessing as mp
import os
import queue as queue_mod
import re
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import yaml
from pydantic import ConfigDict, Field, ValidationError, create_model

from latact.code_tasks import TASKS
from latact.dmp import DMP
from latact.envs import DT, make_env
from latact import skill_lib
from latact.llm_agent import AgentError, ClaudeAgent, ClaudeCodeAgent, CodexAgent, _dump_prompt, fmt_vec, set_dotted


def task_of(cfg):
    return TASKS[cfg["env"].get("task", "relocate")]


# ------------------------------------------------------------------------------------------- policy-side helpers
class Hand:
    """Actuator / kinematics helpers bound to one env (injected into the policy namespace)."""

    def __init__(self, env, n, gravity_comp=True):
        import mujoco

        self.mujoco, self.env, self.u, self.n = mujoco, env, env.unwrapped, n
        m = self.u.model
        self.m, self.gc = m, gravity_comp
        self.gain, self.kp = m.actuator_gainprm[:n, 0].copy(), -m.actuator_biasprm[:n, 1].copy()
        self.mean, self.rng = self.u.act_mean.copy(), self.u.act_rng.copy()
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)[2:] for i in range(n)]  # strip "A_"
        jid = m.actuator_trnid[:n, 0]
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.slide = m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE
        self.gcm = self.gain > 1.5              # stiff servos (arm + wrist) get gravity compensation
        self.scratch = mujoco.MjData(m)
        self.palm_site = getattr(self.u, "S_grasp_site_id", None)
        if self.palm_site is None:
            self.palm_site = self.u.grasp_site_id                          # door
        self.obj_bodies = ({m.body("door").id, m.body("latch").id} if not hasattr(self.u, "obj_body_id")
                           else {self.u.obj_body_id})
        jn = [m.joint(int(j)).name for j in m.actuator_trnid[:n, 0]]
        S = [i for i in range(n) if m.jnt_type[m.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_SLIDE]
        # palm_ik default joints: the 3 slides (relocate); door: its slide + arm rotations; hammer: arm rotations
        self.ik_joints = S if len(S) >= 3 else S + [i for i in range(n) if jn[i].startswith("ARR")]
        root = m.jnt_bodyid[0]                  # hand bodies: the arm's first body and everything below it
        par = m.body_parentid
        self.hand_bodies = set()
        for b in range(m.nbody):
            c = b
            while c != 0 and c != root:
                c = par[c]
            if c == root:
                self.hand_bodies.add(b)

    def to_action(self, q_target):
        """Joint targets (n,) in rad / m -> normalized action (n,) in [-1, 1]. The joints then settle at q_target:
        the actuators are position servos ctrl*gain - kp*q, and the arm's (gain 500, kp 200) differs from 1:1, so
        ctrl = kp/gain * q (+ gravity compensation for the arm and wrist when enabled)."""
        q = np.asarray(q_target, float).reshape(self.n)
        ctrl = self.kp * q / self.gain
        if self.gc:
            ctrl[self.gcm] += self.u.data.qfrc_bias[:self.n][self.gcm] / self.gain[self.gcm]
        return np.clip((ctrl - self.mean) / self.rng, -1.0, 1.0)

    def from_action(self, a):
        """Inverse of to_action: the joint targets an action commands (at the current state)."""
        ctrl = self.mean + np.clip(np.asarray(a, float).reshape(self.n), -1, 1) * self.rng
        if self.gc:
            ctrl = ctrl.copy()
            ctrl[self.gcm] -= self.u.data.qfrc_bias[:self.n][self.gcm] / self.gain[self.gcm]
        return ctrl * self.gain / self.kp

    def palm_fk(self, q):
        """World xyz of the palm grasp point for the leading hand joints q (e.g. the arm), others as they are now."""
        d = self.scratch
        d.qpos[:] = self.u.data.qpos
        q = np.asarray(q, float).ravel()[:self.n]
        d.qpos[:len(q)] = q
        self.mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.palm_site].copy()

    def palm_ik(self, target, q_ref=None, iters=3, joints=None):
        """Joint targets (n,) that put the palm at world xyz `target`: `joints` (default self.ik_joints) are solved by
        least squares through the numeric palm Jacobian, every other joint stays at q_ref (default: current)."""
        q = np.array(self.u.data.qpos[:self.n] if q_ref is None else q_ref, float).reshape(self.n).copy()
        S = np.array(self.ik_joints if joints is None else joints, int)
        tgt = np.asarray(target, float).reshape(3)
        for _ in range(iters):
            p0 = self.palm_fk(q)
            J = np.zeros((3, len(S)))
            for j, i in enumerate(S):
                q1 = q.copy()
                q1[i] += 0.01
                J[:, j] = (self.palm_fk(q1) - p0) / 0.01
            q[S] = np.clip(q[S] + np.linalg.lstsq(J, tgt - p0, rcond=None)[0], self.lo[S], self.hi[S])
        return q

    def touching(self, body):
        """Number of distinct hand bodies in contact with `body` (feedback only, not part of obs)."""
        m, dat, hb = self.m, self.u.data, self.hand_bodies
        bodies = set()
        for c in dat.contact[: dat.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 == body and b2 in hb:
                bodies.add(b2)
            elif b2 == body and b1 in hb:
                bodies.add(b1)
        return len(bodies)

    def contacts(self):
        m, dat, hb = self.m, self.u.data, self.hand_bodies
        bodies = set()
        for c in dat.contact[: dat.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in self.obj_bodies and b2 in hb:
                bodies.add(b2)
            elif b2 in self.obj_bodies and b1 in hb:
                bodies.add(b1)
        return len(bodies)


def build_namespace(spec, hand, api, prims, prim_meta):
    ns = {"np": np, "numpy": np, "math": math, "to_action": hand.to_action, "from_action": hand.from_action,
          "JOINTS": {n: i for i, n in enumerate(hand.names)}, "GROUPS": {k: slice(*v) for k, v in spec.groups.items()},
          "LO": hand.lo.copy(), "HI": hand.hi.copy(), "DT": DT, "N_ACT": spec.n_act, "__name__": "policy_module",
          **spec.extra_ns()}
    if api.get("fk", True):
        ns["palm_fk"] = hand.palm_fk
    if api.get("grasp_rl"):
        g = prim_meta["grasp"]
        ns["GRASP"] = hand.grasp
        ns["palm_ik"] = hand.palm_ik
        ns["PREGRASP"] = {k: (np.array(v) if isinstance(v, list) else v) for k, v in g.items()}
    if api.get("dmp", True):
        ns["DMP"] = DMP
        ns["PRIMS"] = {k: DMP.from_state(v) for k, v in prims.items()}
        ns["PRIM_META"] = {k: (v if k == "table" else np.array(v)) for k, v in prim_meta.items() if k != "grasp"}
    return ns


# --------------------------------------------------------------------------------------------------- evaluation
def run_episode(spec, policy, ns, hand, env, seed, cfg, cam=None):
    ec, lc = cfg["env"], cfg["loop"]
    o, _ = env.reset(seed=int(seed))
    if "PRIMS" in ns:  # fresh primitive instances every episode
        ns["PRIMS"].update({k: DMP.from_state(v.state_dict()) for k, v in ns["PRIMS"].items()})
    if "GRASP" in ns:
        ns["GRASP"].reset_episode()
    mem, rows, frames = {}, [], [cam()] if cam else None
    ret = goal = 0.0
    end, err, t = "time limit", None, 0
    st = spec.stats_init()
    st["first_goal_t"] = None
    st["grasp_t"] = st["grasp_dist"] = None
    T = ec["episode_steps"]
    trace = [] if lc.get("dump_rollouts") else None
    for t in range(T):
        obs = spec.obs(hand, o)
        try:
            a = policy({k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()}, t, mem)
            a = np.asarray(a, float).reshape(-1)
            if a.shape != (spec.n_act,):
                raise ValueError(f"policy returned shape {a.shape}, expected ({spec.n_act},)")
            if not np.isfinite(a).all():
                raise ValueError("policy returned non-finite actions")
        except Exception:
            err, end = traceback.format_exc(limit=6), f"exception at t={t}"
            break
        g = ns.get("GRASP")
        if g is not None and g.active and st["grasp_t"] is None:
            st["grasp_t"] = t
            st["grasp_dist"] = g.palm_obj_dist()
            st["grasp_T"] = g.T
        o, r, term, trunc, info = env.step(a)
        ret += r
        n_c = hand.contacts()
        if g is not None:
            g.observe(a, n_c)        # online learning: chunk reward + on-policy check (no-op unless recording)
        goal += info["success"]
        if info["success"] and st["first_goal_t"] is None:
            st["first_goal_t"] = t
        spec.stats_update(st, hand, t, n_c)
        if t % lc["traj_stride"] == 0:
            rows.append(spec.row(t, mem, obs, a, hand, n_c))
        if trace is not None:
            trace.append(trace_step(spec, t, mem, obs, a, hand, n_c, r, info["success"], g))
        if cam:
            frames.append(cam())
        e = spec.end_check(env, cfg)
        if e:
            end = e
            break
        if term or trunc:
            if t + 1 < T:
                end = "terminated"
            break
    res = dict(seed=int(seed), any_success=bool(goal > 0), goal_steps=int(goal), ret=float(ret), steps=t + 1, end=end,
               error=err, rows=rows, **st)
    res.update(spec.final(hand, st, goal, cfg))
    if trace is not None:
        res["trace"] = trace_columns(trace)
        res["last_phase"] = str(mem.get("phase", ""))[:40]
    return res, frames


ROW_SKIP = {"t", "phase", "palm", "ball", "hammer", "head", "handle", "q", "cmd", "q_arm", "cmd_arm", "thumb", "contacts",
            "depth", "latch", "hinge"}   # already in the obs columns / the full qpos + cmd columns
ROW_RENAME = {"d": "d_palm_handle"}


def _flat(out, key, v):
    v = np.asarray(v, float) if not isinstance(v, (int, float, bool, np.floating, np.integer)) else float(v)
    if isinstance(v, float) or v.ndim == 0:
        out[key] = float(v)
    elif v.ndim == 1 and len(v) == 3:
        out.update({f"{key}_x": v[0], f"{key}_y": v[1], f"{key}_z": v[2]})
    elif v.ndim == 1 and len(v) <= 8:
        out.update({f"{key}_{i}": v[i] for i in range(len(v))})


def trace_step(spec, t, mem, obs, a, hand, n_c, r, at_goal, g):
    """One step of the full rollout trace (flat dict of scalars; see agent_skills/shared/SKILL.head.md)."""
    out = dict(t=t, phase=str(mem.get("phase", ""))[:40], reward=float(r), at_goal=float(bool(at_goal)),
               contacts=float(n_c))
    if g is not None:
        out["grasp_active"] = float(bool(g.active))
    for k, v in obs.items():
        if k not in ("qpos", "qvel") and not (hasattr(v, "ndim") and getattr(v, "ndim", 0) > 1):
            _flat(out, k, v)
    for k, v in spec.row(t, mem, obs, a, hand, n_c).items():
        if k not in ROW_SKIP:
            _flat(out, ROW_RENAME.get(k, k), v)
    out.update(spec.trace_extra(hand))
    q, cmd = obs["qpos"], hand.from_action(a)
    for i, n in enumerate(hand.names):
        out[f"qpos_{n}"] = float(q[i])
        out[f"cmd_{n}"] = float(cmd[i])
    return out


def trace_columns(steps):
    if not steps:
        return {}
    cols = {}
    for k in steps[0]:
        vals = [s.get(k) for s in steps]
        cols[k] = np.array(vals) if k == "phase" else np.array([np.nan if v is None else v for v in vals], np.float32)
    return cols


def write_rollouts(res, d):
    """iter_XX/rollouts/: seed_<s>.npz (full per-step trace) + episodes.jsonl (per-episode results). Pops the traces."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "episodes.jsonl"), "w") as f:
        for r in res:
            tr = r.pop("trace", None)
            if tr:
                np.savez_compressed(os.path.join(d, f"seed_{r['seed']}.npz"), **tr)
            e = {k: v for k, v in r.items() if k not in ("rows", "grasp_tr")}
            e.setdefault("last_phase", "")
            f.write(json.dumps(e, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)) + "\n")


def _worker(code, seeds, cfg, prims, prim_meta, video_dir, video_seeds, q):
    """Child process: exec the policy code, run the episodes, put (seed results | error) on q."""
    try:
        import torch  # noqa: F401  (imported by llm_agent; keep it single-threaded)

        torch.set_num_threads(1)
        spec, ec = task_of(cfg), cfg["env"]
        render = bool(video_dir and set(video_seeds) & set(seeds))
        size = cfg["logging"].get("video_size", 256)
        env = make_env(spec.name, "std", "none", render=render, width=size, height=size,
                       max_episode_steps=ec["episode_steps"])
        env.reset(seed=0)
        hand = Hand(env, spec.n_act, cfg["policy_api"].get("gravity_comp", True))
        if cfg["policy_api"].get("grasp_rl"):
            from latact.grasp_skill import GraspSkill
            from latact.llm_agent import resolve

            pa = cfg["policy_api"]
            hand.grasp = GraspSkill(resolve(pa["grasp_rl"]), hand.u, spec.n_act, record=pa.get("_record", False),
                                    stochastic=pa.get("_stochastic", False), task=spec.name)
        ns = build_namespace(spec, hand, cfg["policy_api"], prims, prim_meta)
        try:
            exec(compile(code, "policy.py", "exec"), ns)
            policy = ns.get("policy")
            if not callable(policy):
                raise NameError("the code does not define a function policy(obs, t, mem)")
        except Exception:
            tb = traceback.format_exc(limit=6)
            q.put(("ok", [dict(seed=int(s), success=False, any_success=False, goal_steps=0, ret=0.0, steps=0,
                               end="code failed to load", error=tb, rows=[]) for s in seeds]))
            return
        out = []
        for s in seeds:
            cam = (lambda: env.render().copy()) if render and s in video_seeds else None
            r, frames = run_episode(spec, policy, ns, hand, env, s, cfg, cam)
            if getattr(hand, "grasp", None) is not None and hand.grasp.record:
                r["grasp_tr"] = hand.grasp.end_episode()
            if frames:
                import imageio.v2 as imageio

                imageio.mimsave(os.path.join(video_dir, f"seed_{s}.mp4"), frames, fps=cfg["logging"].get("video_fps", 50))
            out.append(r)
        env.close()
        q.put(("ok", out))
    except BaseException:
        q.put(("crash", traceback.format_exc(limit=8)))


def evaluate(code, seeds, cfg, prims, prim_meta, video_dir=None, n_videos=0):
    """Runs the policy on all seeds in `workers` child processes; returns a list of per-episode results (seed order)."""
    lc = cfg["loop"]
    seeds = [int(s) for s in seeds]
    nw = max(1, min(lc.get("workers", 4), len(seeds)))
    chunks = [seeds[i::nw] for i in range(nw)]
    video_seeds = seeds[:n_videos] if video_dir else []
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(code, c, cfg, prims, prim_meta, video_dir, video_seeds, q), daemon=True)
             for c in chunks]
    for p in procs:
        p.start()
    deadline = time.time() + lc.get("startup_timeout_s", 120) + lc.get("episode_timeout_s", 30) * len(chunks[0])
    got, crash = {}, None
    for _ in procs:
        try:
            kind, payload = q.get(timeout=max(1.0, deadline - time.time()))
        except queue_mod.Empty:
            break
        if kind == "ok":
            got.update({r["seed"]: r for r in payload})
        else:
            crash = payload
    for p in procs:
        p.join(timeout=1)
        if p.is_alive():
            p.terminate()
    res = []
    for s in seeds:
        res.append(got.get(s) or dict(seed=s, success=False, any_success=False, goal_steps=0, ret=0.0, steps=0,
                                      end="timeout / crash" if crash is None else "worker crashed",
                                      error=crash or f"evaluation exceeded the time limit", rows=[]))
    return res


def eval_summary(res):
    return dict(n=len(res), success=float(np.mean([r["success"] for r in res])),
                any_success=float(np.mean([r["any_success"] for r in res])),
                mean_return=float(np.mean([r["ret"] for r in res])),
                mean_goal_steps=float(np.mean([r["goal_steps"] for r in res])),
                errors=sum(r.get("error") is not None for r in res))


# ------------------------------------------------------------------------------------------------------ prompts
def system_prompt(cfg, spec, hand, prim_meta, prims):
    api, n = cfg["policy_api"], spec.n_act
    jt = "\n".join(f"  {i:2d} {hand.names[i]:6s} [{hand.lo[i]:+.3f}, {hand.hi[i]:+.3f}]" for i in range(n))
    s = [
        "You are a robotics engineer writing a Python control policy for a simulated dexterous robot hand. Your code "
        "is run closed-loop in the simulator, you get back the evaluation results, and you improve the code.",
        "",
        "## Task",
        *spec.task_doc(cfg, hand),
        "",
        "## Policy interface",
        f"Write a function  `policy(obs, t, mem) -> np.ndarray` of shape ({n},)  called once per control step:",
        *spec.obs_doc(),
        "  t   the control step (0 .. T-1);  mem  a dict, empty at the start of each episode, kept between steps: keep "
        "your per-episode state (phase, timers, DMP instances, ...) in it, not in globals. Set mem['phase'] to a "
        "short string naming the current phase: it is shown in the trajectory table of your feedback.",
        f"The return value is the normalized action in [-1, 1] for all {n} actuators (clipped). Every actuator is a "
        "position servo; -1 / +1 map to the ends of its control range. Use the helper `to_action(q_target)` to "
        f"command joint positions directly: it converts a ({n},) array of joint targets (rad, m) into the action so "
        "the joint settles at the target (the arm servos are stiff, gain 500: they track in ~0.2-0.5 s and "
        f"overshoot on large jumps; {spec.servo_doc})."
        + (" It also compensates gravity on the arm and wrist." if api.get("gravity_comp", True) else spec.no_gc_doc),
        "",
        "## Actuators (index, name, joint range = valid targets)",
        jt,
        *spec.kin_doc(hand, api),
        "",
        *spec.demo_doc(prim_meta, prims, api, cfg["env"]["episode_steps"]),
        "",
        *(grasp_doc(spec, hand, prim_meta["grasp"], cfg) if api.get("grasp_rl") else []),
        "## Available names",
        "np / numpy, math, to_action, from_action (action -> joint targets), "
        + ("palm_fk, " if api.get("fk", True) else "") + ("palm_ik, GRASP, PREGRASP, " if api.get("grasp_rl") else "") + ("DMP, PRIMS, PRIM_META, " if api.get("dmp", True) else "")
        + f"JOINTS (name -> index), GROUPS (name -> slice), LO / HI (joint ranges), {spec.extra_names}N_ACT, DT. Only "
        "numpy and the Python standard library are installed for your code; no file / network access. Keep a step "
        "well under 10 ms.",
        "",
        "## Answer",
        "A JSON object (its schema is enforced): \"analysis\" (what the last evaluation shows: which phase fails "
        "and why, with evidence from the numbers), \"plan\" (what you change and what you expect), \"code\" "
        "(the COMPLETE Python source defining policy(obs, t, mem); no markdown fences).",
    ]
    if cfg["agent"].get("tools"):
        s += ["", "## Tools",
              "You work in a directory with read access to your run's rollouts (rollouts/), two skills "
              f"(shared-analysis: tools and lessons shared by all tasks; {spec.name}-analysis: for this task only) "
              "and a scratch/ directory. You can Read / Grep / Glob files, run the library's Python tools "
              "(`python lib/shared/tools/<t>.py ...`, `python lib/task/tools/<t>.py ...`), and add new tools and notes "
              "to the library (lib/shared/{tools,notes}/, lib/task/{tools,notes}/). Your policy code cannot use any of "
              "this: it still runs in the simulator with only the names listed above. You have at most "
              f"{cfg['agent'].get('max_turns', 30)} turns in total (each tool call uses one): keep the analysis focused "
              "and leave room to finish with the JSON answer."]
    if cfg["prompt"].get("extra_instructions"):
        s += ["", "## Additional instructions", cfg["prompt"]["extra_instructions"].strip()]
    return "\n".join(s)


def grasp_doc(spec, hand, g, cfg):
    """System-prompt section for policy_api.grasp_rl: the learned grasp policy and how to hand over to it."""
    qm, qs = np.array(g["q_mean"]), np.array(g["q_std"])
    S = np.where(hand.slide)[0]
    dp = g["dist_pcts"]
    ikn = ", ".join(hand.names[i] for i in hand.ik_joints)
    skill = {"door": f"starting with the palm already next to the door handle, it grasps the handle, presses it down to "
                     f"release the latch and pulls the door open (trained to hinge > 1.0 rad held for 25 steps; it "
                     f"succeeded in ~90% of its training starts). It does not know the env's success threshold (1.35 rad)",
             "hammer": "starting with the palm already next to the hammer handle, it grasps the hammer and lifts it "
                       "(~6+ cm) and holds it; it succeeded in ~97% of its training starts. It knows nothing about the nail",
             "relocate": "starting with the palm already next to the ball in a pre-grasp pose, it closes in, grasps and "
                         "lifts the ball (~6+ cm) and holds it; it succeeded in ~97% of its training starts. It knows "
                         "nothing about the target"}[spec.name]
    after = {"door": "keep the door open / open it further if needed", "hammer": "use the held hammer to drive the nail",
             "relocate": "carry the ball to the target"}[spec.name]
    return [
        "## Learned grasp policy (latent-action RL) -- use it for the grasp",
        f"You control the hand together with a learned low-level grasp policy, `GRASP`: a reinforcement-learning policy "
        f"that acts in the latent action space of a VAE trained on the human demos (it outputs an 8-D latent z every "
        f"4 steps; a frozen decoder turns z into commands for ALL "
        f"{spec.n_act} actuators, arm included). It was trained only for the residual, close-range part of the task: "
        f"{skill}, and does no long-range reaching. You never produce latents yourself.",
        "Your job is the high-level arm motion, in CARTESIAN coordinates: write the script that moves the hand from its "
        f"initial pose to a pre-grasp pose next to the {spec.obj} (where GRASP was trained), hand over to GRASP, and "
        f"take care of what comes after the grasp ({after}).",
        "API:",
        "  `palm_ik(target_xyz, q_ref=None, joints=None) -> q (N_ACT,)`: joint targets that put the palm at world xyz "
        f"target_xyz by solving the joints `joints` (default: {ikn}; least squares, so with fewer than 3 effective "
        "joints it gets as close as it can); all other joints are kept at q_ref (default: the current joint positions). "
        "Command it with `to_action(q)`. Move gradually (interpolate the palm target over tens of steps): large jumps "
        "overshoot.",
        "  `GRASP.start()`: hand over now (restarts the policy's clock; its time budget GRASP.T = "
        "base + 5 steps per cm of the current palm-object distance, ~100-250 steps). `GRASP.act() -> action (N_ACT,)`: the "
        "policy's normalized action for THIS step; call it exactly once per control step while it is in control "
        "(it calls start() itself if needed). `GRASP.active`, `GRASP.t` (steps since start), `GRASP.T`, `GRASP.done` "
        "(t >= T: its training horizon is over; it still works, but past T it is outside what it was trained on), "
        "`GRASP.z` (its last latent).",
        "  You may combine its action with your own commands, e.g. keep the GRASP fingers but override the arm: "
        "q = from_action(GRASP.act()); q[arm joints] = your targets; return to_action(q). Overriding the arm before the "
        "grasp is secure will likely make it fail.",
        f"Pre-grasp region where GRASP was trained (`PREGRASP`, statistics of its {spec.obj}-relative training starts):",
        f"  palm - {spec.obj}: mean {fmt_vec(np.array(g['palm_minus_obj_mean']), 3)}, std "
        f"{fmt_vec(np.array(g['palm_minus_obj_std']), 3)} (PREGRASP['palm_minus_obj_mean'/'_std']; the {spec.obj} point is {spec.obj_point}); |palm - {spec.obj}| "
        f"percentiles 5/25/50/75/95: {', '.join(f'{x:.3f}' for x in dp)} m (PREGRASP['dist_pcts']).",
        "  joint angles (PREGRASP['q_mean'], ['q_std'], all N_ACT joints; the slide entries only reflect where the "
        f"{spec.obj} happened to be): " + ", ".join(f"{hand.names[i]} {qm[i]:+.2f}+-{qs[i]:.2f}" for i in range(spec.n_act)
                                                     if i not in S or len(S) < 3) + ".",
        *(["  GRASP keeps learning ONLINE: after every evaluation it is fine-tuned (SAC) on the grasps your script hands "
            "to it, so it adapts to your handover pose over the iterations; a consistent handover helps it most. "
            "Only steps where you return GRASP's action unchanged are used for learning."]
          if (cfg["policy_api"].get("grasp_online") or {}).get("enabled") else []),
        "  The training starts were at rest (zero velocity). Hand over close to this region (rotations, wrist and "
        "fingers near q_mean, palm offset near the mean), with the hand settled; far outside it the policy may fail.",
        "",
    ]


def feedback_text(res, cfg):
    spec, lc = task_of(cfg), cfg["loop"]
    s = eval_summary(res)
    out = [f"Success {sum(r['success'] for r in res)}/{len(res)} (rate {s['success']:.2f}); any step at the goal "
           f"{s['any_success']:.2f}; mean return {s['mean_return']:.1f}; mean steps at goal {s['mean_goal_steps']:.1f}.",
           spec.table_header + "\n" + "\n".join(spec.table_row(r) for r in res)]
    if cfg["policy_api"].get("grasp_rl"):
        out.append("Grasp-policy handover per episode (seed: step GRASP took over, palm-ball distance then, its time "
                   "budget T):\n" + "; ".join(
                       f"{r['seed']}: " + (f"t={r['grasp_t']}, {r['grasp_dist']:.3f} m, T={r.get('grasp_T')}"
                                           if r.get("grasp_t") is not None else "never") for r in res))
    errs = {}
    for r in res:
        if r.get("error"):
            errs.setdefault(r["error"], []).append(r["seed"])
    for e, seeds in list(errs.items())[:2]:
        out.append(f"Error in seeds {seeds}:\n{e.strip()[-2500:]}")
    fails = [r for r in res if not r["success"] and r["rows"]]
    show = (fails + [r for r in res if r["success"] and r["rows"]])[: lc.get("traj_episodes", 2)]
    for r in show:
        out.append(f"Trajectory (every {lc['traj_stride']} steps, {'success' if r['success'] else 'failure'}):\n"
                   + spec.traj_header(r) + "\n" + "\n".join(spec.traj_row(x) for x in r["rows"]))
    return "\n\n".join(out)


def iteration_prompt(spec, it, history, last, best, tools=False):
    p = [f"## Iteration {it}"]
    if not history:
        p.append("Write the first version of the policy."
                 + (" Your workspace has analysis tools and lessons from earlier agents (skills shared-analysis and "
                    f"{spec.name}-analysis; read lib/shared/SKILL.md and lib/task/SKILL.md, especially the notes)."
                    if tools else ""))
        return p
    p.append("Results so far (training seeds):\n" + "\n".join(
        f"  iteration {h['iter']}: success {h['train']['success']:.2f}, mean return {h['train']['mean_return']:.1f}"
        + (f", {h['train']['errors']} episodes with errors" if h['train']['errors'] else "") for h in history))
    p.append(f"### Your latest code (iteration {last['iter']})\n{last['code']}")
    p.append(f"### Its evaluation\n{last['feedback']}")
    if best is not None and best["iter"] != last["iter"]:
        p.append(f"### Your best code so far (iteration {best['iter']}, success {best['train']['success']:.2f})\n"
                 f"{best['code']}")
    if tools:
        p.append(f"The full per-step rollouts of all your iterations so far are in rollouts/iter_00 .. "
                 f"rollouts/iter_{last['iter']:02d} (training seeds only). Use the analysis tools (skills "
                 f"shared-analysis and {spec.name}-analysis: lib/shared/SKILL.md, lib/task/SKILL.md) to find out where "
                 "and why episodes fail before you change the code. If you wrote analysis code that would help again, "
                 "or learned a verified lesson about this robot / task, save it to the library (see the skill).")
    p.append(f"Diagnose what went wrong from the numbers above (which phase fails: {spec.phases}?), then return an "
             "improved, complete policy. You may start over from the best version.")
    return p


# ----------------------------------------------------------------------------------------------------- backends
def code_model():
    strict = ConfigDict(extra="forbid")
    return create_model(
        "CodePolicy", __config__=strict,
        analysis=(str, Field(description="What the last evaluation shows (which phase fails and why); for the first "
                                         "iteration, your approach.")),
        plan=(str, Field(description="What you change and what you expect.")),
        code=(str, Field(description="The complete Python source defining policy(obs, t, mem) -> action array.")))


class FileCodeAgent:
    """Human / external agent in the loop: writes <out>/pending/call_XXX.txt and waits for call_XXX.answer.json
    ({"analysis", "plan", "code"}) or call_XXX.answer.py (just the code)."""

    def __init__(self, cfg, work_dir):
        self.cfg, self.dir, self.n = cfg, os.path.join(work_dir, "pending"), 0
        os.makedirs(self.dir, exist_ok=True)

    def __call__(self, system, static_parts, parts, model):
        prefix = os.path.join(self.dir, f"call_{self.n:03d}")
        self.n += 1
        _dump_prompt(prefix, parts, system if self.n == 1 else None)
        print(f"  waiting for {prefix}.answer.json or .answer.py", flush=True)
        t0 = time.time()
        while not any(os.path.exists(prefix + e) for e in (".answer.json", ".answer.py")):
            if time.time() - t0 > self.cfg.get("timeout", 600):
                raise AgentError(f"no answer at {prefix}.answer.*")
            time.sleep(self.cfg.get("poll_s", 1.0))
        time.sleep(0.2)
        try:
            if os.path.exists(prefix + ".answer.py"):
                return model(analysis="", plan="", code=open(prefix + ".answer.py").read()), {}
            return model.model_validate(json.load(open(prefix + ".answer.json"))), {}
        except (json.JSONDecodeError, ValidationError) as e:
            raise AgentError(f"bad answer at {prefix}: {e}") from e


def make_code_agent(cfg, out):
    ac = cfg["agent"]
    b = ac["backend"]
    if b == "claude":
        return ClaudeAgent(ac)
    if b == "claude_code":
        return ClaudeCodeAgent(ac, out)
    if b == "codex":
        return CodexAgent(ac, out)
    if b == "file":
        return FileCodeAgent(ac, out)
    raise ValueError(f"unknown agent.backend {b} (claude | claude_code | codex | file)")


def strip_fences(code):
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    return m.group(1) if m else code


# --------------------------------------------------------------------------------------------------------- main
def demo_cfg(cfg, spec):
    """demo.npz may be a single path (relocate configs) or a {task: path} mapping; same for grasp_window."""
    dc = dict(cfg["demo"])
    for k, default in (("npz", spec.default_npz), ("grasp_window", 60)):
        v = dc.get(k, default)
        dc[k] = v.get(spec.name, default) if isinstance(v, dict) else v
    return dc


def setup(cfg):
    spec, api = task_of(cfg), cfg["policy_api"]
    prims, meta = spec.fit_prims(demo_cfg(cfg, spec))
    if api.get("grasp_rl"):
        from latact.grasp_skill import pregrasp_stats

        meta["grasp"] = pregrasp_stats(api.get("grasp_cfg", "latact/configs/grasp_rl.yaml"), spec.name)
    env = make_env(spec.name, "std", "none", max_episode_steps=cfg["env"]["episode_steps"])
    env.reset(seed=cfg["env"]["seed"])
    hand = Hand(env, spec.n_act, api.get("gravity_comp", True))
    system = system_prompt(cfg, spec, hand, meta, prims)
    env.close()
    meta = {k: (v if k in ("table", "grasp") else np.asarray(v).tolist()) for k, v in meta.items()}
    return system, prims, meta


def test_eval(code, cfg, prims, meta, out, name="test_eval"):
    cfg = copy.deepcopy(cfg)
    cfg["loop"]["dump_rollouts"] = False      # held-out episodes are never shown to the agent
    lc, ec = cfg["loop"], cfg["env"]
    seeds = [ec["test_seed"] + i for i in range(lc["test_episodes"])]
    t0 = time.time()
    res = evaluate(code, seeds, cfg, prims, meta, os.path.join(out, "videos") if cfg["logging"].get("videos") else None,
                   cfg["logging"].get("videos", 0))
    s = dict(eval_summary(res), wall_s=round(time.time() - t0, 1))
    json.dump(dict(summary=s, episodes=[{k: v for k, v in r.items() if k != "rows"} for r in res]),
              open(os.path.join(out, f"{name}.json"), "w"), indent=1, default=float)
    return s



PROGRESS_COLS = ["time", "task", "method", "seed", "iter", "train_success", "train_any_success", "train_return",
                 "heldout_success", "heldout_any_success", "best_iter_so_far", "best_train_so_far", "best_heldout_so_far",
                 "errors", "llm_latency_s", "llm_turns", "tool_calls", "tools_created", "notes_created", "lib_version",
                 "run_dir"]


def append_progress(path, out, task, labels, rec, history, best, usage):
    """One row per finished iteration (appended under a lock; several runs share the file)."""
    import csv
    import fcntl

    tr, te = rec["train"], rec.get("test") or {}
    bh = next((h for h in history if h["iter"] == best["iter"]), {})
    added = [a for a in usage.get("lib_added", []) if a.get("status") == "merged"]
    f2 = lambda x: "" if x is None else round(float(x), 4)
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), task=task, method=labels.get("method", ""),
               seed=labels.get("seed", ""), iter=rec["iter"], train_success=f2(tr["success"]),
               train_any_success=f2(tr["any_success"]), train_return=round(tr["mean_return"], 1),
               heldout_success=f2(te.get("success")), heldout_any_success=f2(te.get("any_success")),
               best_iter_so_far=best["iter"], best_train_so_far=f2(best["train"]["success"]),
               best_heldout_so_far=f2((bh.get("test") or {}).get("success")), errors=tr["errors"],
               llm_latency_s=rec.get("latency_s"), llm_turns=usage.get("turns", ""), tool_calls=usage.get("tool_calls", ""),
               tools_created=sum(a["kind"] == "tools" for a in added), notes_created=sum(a["kind"] == "notes" for a in added),
               lib_version=usage.get("lib_version", ""), run_dir=out)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            new = f.tell() == 0 and os.path.getsize(path) == 0
            w = csv.DictWriter(f, PROGRESS_COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="latact/configs/code_agent.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--eval_only", default=None, help="score this policy .py on the test seeds (no LLM)")
    ap.add_argument("--resume", default=None, help="continue the run in this directory (its config.yaml + iter_XX/)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(a.resume, "config.yaml") if a.resume else a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_dotted(cfg, k, v)
    ac, lc, ec = cfg["agent"], cfg["loop"], cfg["env"]
    if isinstance(cfg["policy_api"].get("grasp_rl"), dict):   # {task: checkpoint}
        cfg["policy_api"]["grasp_rl"] = cfg["policy_api"]["grasp_rl"].get(task_of(cfg).name)
    backend = "eval" if a.eval_only else ac["backend"]
    out = a.resume or cfg["logging"]["out_dir"].format(task=task_of(cfg).name, backend=backend, dmp="dmp" if cfg["policy_api"].get("dmp", True)
                                           else "nodmp", time=time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    system, prims, meta = setup(cfg)
    open(os.path.join(out, "system_prompt.txt"), "w").write(system)
    if not a.eval_only:
        open(os.path.join(out, "RUNNING"), "w").write(str(os.getpid()))

    if a.eval_only:
        code = open(a.eval_only).read()
        s = test_eval(code, cfg, prims, meta, out)
        print(f"{a.eval_only}: test success {s['success']:.3f} any {s['any_success']:.3f} return {s['mean_return']:.1f} "
              f"({s['n']} episodes, {s['errors']} with errors, {s['wall_s']}s) -> {out}")
        return

    agent, schema = make_code_agent(cfg, out), code_model()
    print(f"code agent: backend={ac['backend']} {ac.get('model') or ''} dmp={cfg['policy_api'].get('dmp', True)} -> {out}",
          flush=True)
    train_seeds = [ec["seed"] + i for i in range(lc["train_episodes"])]
    history, best, last = [], None, None
    # grasp policy online learning: SAC fine-tuning between iterations on the grasps the scripts hand over
    pa = cfg["policy_api"]
    oc = (pa.get("grasp_online") or {}) if pa.get("grasp_rl") else {}
    gstate = dict(ckpt=pa.get("grasp_rl"))
    online = None
    if oc.get("enabled"):
        from latact.grasp_skill import OnlineSAC
        from latact.llm_agent import resolve

        init = resolve(pa["grasp_rl"])
        if a.resume:  # continue from the latest saved weights (the replay buffer is not saved)
            saved = sorted(f for f in (os.path.join(out, d, "grasp_online.pt") for d in os.listdir(out)
                                       if d.startswith("iter_")) if os.path.exists(f))
            init = saved[-1] if saved else init
        online = OnlineSAC(init, oc, oc.get("device", "cuda"))
        gstate["ckpt"] = online.save(os.path.join(out, "grasp_online_init.pt"))
        print(f"grasp policy online learning on ({init}, device {online.device})", flush=True)

    def rcfg(record=False, stochastic=False):
        """Runtime config for the evaluation workers: the current grasp weights + recording flags."""
        c = copy.deepcopy(cfg)
        if pa.get("grasp_rl"):
            c["policy_api"].update(grasp_rl=gstate["ckpt"], _record=record, _stochastic=stochastic)
        return c
    if a.resume:  # reload the finished iterations
        for it in range(lc["iterations"]):
            d = os.path.join(out, f"iter_{it:02d}")
            if not all(os.path.exists(os.path.join(d, f)) for f in ("answer.json", "policy.py", "eval.json", "feedback.txt")):
                break
            ans_d, tr = json.load(open(os.path.join(d, "answer.json"))), json.load(open(os.path.join(d, "eval.json")))["summary"]
            last = dict(iter=it, code=open(os.path.join(d, "policy.py")).read(), feedback=open(os.path.join(d, "feedback.txt")).read(),
                        train=tr)
            rec = dict(iter=it, train=tr, latency_s=ans_d.get("latency_s"), usage=ans_d.get("usage"), plan=ans_d.get("plan"))
            missing_test = lc.get("test_every_iter") and not os.path.exists(os.path.join(d, "test_eval.json"))
            if missing_test:  # interrupted between the train eval and the held-out eval: redo the held-out eval
                print(f"  [iter {it}] held-out eval missing: running it now", flush=True)
                test_eval(last["code"], rcfg(), prims, meta, d)
            if os.path.exists(os.path.join(d, "test_eval.json")):
                rec["test"] = json.load(open(os.path.join(d, "test_eval.json")))["summary"]
            history.append(rec)
            if best is None or (tr["success"], tr["mean_return"]) > (best["train"]["success"], best["train"]["mean_return"]):
                best = last
            if missing_test and cfg["logging"].get("progress_csv"):  # its progress row was never written either
                append_progress(cfg["logging"]["progress_csv"], out, task_of(cfg).name, cfg["logging"].get("labels") or {},
                                rec, history, best, (ans_d.get("usage") or {}))
        print(f"resumed {len(history)} iterations from {out}", flush=True)
    summary = dict(task=task_of(cfg).name, backend=ac["backend"], model=ac.get("model"), policy_api=cfg["policy_api"],
                   train_seeds=train_seeds, iterations=history)
    tools = bool(ac.get("tools"))
    lib = os.path.abspath(ac.get("skill_lib") or "runs_code/cmp/skill_lib")
    ws = os.path.join(out, "agent_ws")
    labels = cfg["logging"].get("labels") or {}
    author = dict(task=task_of(cfg).name, method=labels.get("method", "?"), seed=labels.get("seed"), run=out)
    for it in range(len(history), lc["iterations"]):
        if os.path.exists(os.path.join(out, "STOP")):
            print(f"STOP file found: ending the loop after {len(history)} iterations ({open(os.path.join(out, 'STOP')).read().strip()})",
                  flush=True)
            break
        it_dir = os.path.join(out, f"iter_{it:02d}")
        os.makedirs(it_dir, exist_ok=True)
        parts = [("text", x) for x in iteration_prompt(task_of(cfg), it, history, last, best, tools)]
        snap = None
        if tools:
            snap = skill_lib.prepare_workspace(ws, lib, task_of(cfg).name, out)
            agent.workspace = ws
        _dump_prompt(os.path.join(it_dir, "prompt"), parts, system if it == 0 else None)
        ans, usage, tc = None, {}, time.time()
        attempt, waited = 0, 0.0
        while attempt < ac.get("max_errors", 3):
            try:
                ans, usage = agent(system, [], parts, schema)
                break
            except AgentError as e:
                print(f"  [iter {it}] agent error: {e}", flush=True)
                if re.search(r"usage limit|hit your .*limit|rate.?limit|out of usage|overloaded", str(e), re.I) \
                        and waited < ac.get("limit_max_wait_s", 6 * 3600):
                    w = ac.get("limit_wait_s", 900)
                    print(f"  [iter {it}] usage / rate limit: waiting {w}s (waited {waited:.0f}s so far)", flush=True)
                    time.sleep(w)
                    waited += w
                    continue
                attempt += 1
        if ans is None:
            print(f"the agent failed repeatedly at iteration {it}; stopping the loop and testing the best iteration so far",
                  flush=True)
            break
        usage.pop("thinking", None)
        if tools:
            usage["lib_version"] = snap["version"]
            try:
                recs = skill_lib.merge_new(ws, lib, task_of(cfg).name, snap, dict(author, iter=it))
            except Exception as e:  # the library must never stop the run
                recs = [dict(status="merge error", reason=repr(e))]
            usage["lib_added"] = [{k: r.get(k) for k in ("kind", "scope", "status", "name", "reason", "demoted")} for r in recs]
            for r in recs:
                print(f"  [iter {it}] library: {r.get('kind')} {r.get('name')} -> {r.get('status')} "
                      f"({r.get('scope')}{', demoted' if r.get('demoted') else ''}) {(r.get('reason') or '')[:120]}", flush=True)
        code = strip_fences(ans.code)
        json.dump(dict(ans.model_dump(), usage=usage, latency_s=round(time.time() - tc, 1)),
                  open(os.path.join(it_dir, "answer.json"), "w"), indent=1)
        open(os.path.join(it_dir, "policy.py"), "w").write(code)
        res = evaluate(code, train_seeds, rcfg(online is not None, oc.get("explore_train", False)), prims, meta)
        if lc.get("dump_rollouts"):
            write_rollouts(res, os.path.join(it_dir, "rollouts"))
        tr = eval_summary(res)
        fb = feedback_text(res, cfg)
        ost = None
        if online is not None:
            n0 = len(online)
            online.add([x for r in res for x in (r.pop("grasp_tr", None) or [])])
            ost = dict(feedback_transitions=len(online) - n0)
            if oc.get("practice_episodes", 0):  # extra data: this iteration's script, exploring GRASP
                ps = [oc.get("practice_seed", 20000) + 1000 * it + i for i in range(oc["practice_episodes"])]
                prac = evaluate(code, ps, rcfg(True, True), prims, meta)
                online.add([x for r in prac for x in (r.pop("grasp_tr", None) or [])])
                ost["practice_success"] = eval_summary(prac)["success"]
            new = len(online) - n0
            ost.update(online.update(max(int(round(oc.get("utd", 1.0) * new)), oc.get("min_updates", 0))),
                       new_transitions=new)
            gstate["ckpt"] = online.save(os.path.join(it_dir, "grasp_online.pt"))
            print(f"  [iter {it}] grasp online: {new} new transitions (buffer {len(online)}), "
                  f"{ost.get('updates', 0)} SAC updates, q_loss {ost.get('q_loss', float('nan')):.3g}"
                  + (f", practice success {ost['practice_success']:.2f}" if "practice_success" in ost else ""), flush=True)
            fb += (f"\n\nGRASP was then fine-tuned online on {new} of its chunks from these "
                   + (f"and {oc['practice_episodes']} practice " if oc.get("practice_episodes") else "")
                   + f"episodes ({ost.get('updates', 0)} SAC updates); the next evaluation uses the updated policy.")
        json.dump(dict(summary=tr, episodes=res), open(os.path.join(it_dir, "eval.json"), "w"), indent=1, default=lambda
                  x: x.tolist() if hasattr(x, "tolist") else float(x))
        open(os.path.join(it_dir, "feedback.txt"), "w").write(fb)
        last = dict(iter=it, code=code, feedback=fb, train=tr)
        rec = dict(iter=it, train=tr, latency_s=round(time.time() - tc, 1), usage=usage, plan=ans.plan)
        if ost:
            rec["grasp_online"] = ost
        if lc.get("test_every_iter"):
            rec["test"] = test_eval(code, rcfg(), prims, meta, it_dir)
        history.append(rec)
        if best is None or (tr["success"], tr["mean_return"]) > (best["train"]["success"], best["train"]["mean_return"]):
            best = last
        if cfg["logging"].get("progress_csv"):
            append_progress(cfg["logging"]["progress_csv"], out, task_of(cfg).name, labels, rec, history, best, usage)
        print(f"iter {it}: train success {tr['success']:.2f} return {tr['mean_return']:.1f} errors {tr['errors']} "
              f"({rec['latency_s']}s) | {ans.plan[:120]}", flush=True)
        summary["best_iter"] = best["iter"]
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        if tr["success"] >= lc.get("stop_at_success", 1.01):
            break
    if best is None:
        raise RuntimeError("no iteration finished: nothing to test")
    open(os.path.join(out, "best_policy.py"), "w").write(best["code"])
    s = test_eval(best["code"], rcfg(), prims, meta, out)  # with the final (online-updated) grasp weights
    summary["test"] = s
    summary["grasp_ckpt"] = gstate["ckpt"]
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    with _suppress(FileNotFoundError):
        os.remove(os.path.join(out, "RUNNING"))
    print(f"best iteration {best['iter']} (train {best['train']['success']:.2f}): TEST success {s['success']:.3f} "
          f"any {s['any_success']:.3f} return {s['mean_return']:.1f} over {s['n']} held-out episodes -> {out}")


if __name__ == "__main__":
    main()
