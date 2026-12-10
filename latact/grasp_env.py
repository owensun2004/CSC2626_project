"""Grasp env (relocate / door / hammer): episodes start with the hand already near the object (a perturbed human
pre-grasp frame), so a low-level policy only has to learn the final approach + grasp (+ lift / latch + pull). The
premise: a high-level controller (e.g. the LLM agent) brings the arm near the object; this policy takes over from
there. The policy commands the whole hand (arm included) through the latent action decoder.

Per task:
  relocate  object = ball;   start before the ball rises;     success = ball lifted (and held near the palm)
  hammer    object = hammer; start before the hammer rises;   success = hammer lifted (and held near the palm)
  door      object = handle; start before the latch turns;    success = latch released and door opened past
                                                                env.open_success rad (held, and open at the end)

Start states (StartSampler):
  1. pick a human demo and the frame `back` steps before its event (object rises / latch turns), back ~ U[back_min,
     back_max]. relocate demos store the sim state; door / hammer (Minari) demos only store observations, so the sim
     state is rebuilt from the observation (door: the missing ARTz slide from the palm position and the door position
     from the handle; hammer: the hammer joints from its pose and the board height from the nail).
  2. relocate: optionally move the whole scene (ball + hand, rigidly) so the ball lands anywhere in the env's range
  3. perturb the hand: palm offset relative to the object (world xyz; realized with the arm slides where the arm has
     them, the rest by moving the object the other way: door body / hammer xy), arm rotations, wrist + finger joints
  4. reject states where the hand penetrates anything (object, table, door frame) or a slide leaves its range
A curriculum level in [0, 1] scales the perturbations and back_max (level 1 = the configured values).

Visualize start states:  python -m latact.grasp_env --set task=door --viz runs_grasp/starts_door.png [--level 0.3]
"""
import argparse
import copy

import mujoco
import numpy as np
import yaml

from latact.envs import make_env

ACT_DIM = {"relocate": 30, "door": 28, "hammer": 26}
OBJ_NAME = {"relocate": "ball", "door": "handle", "hammer": "hammer"}


def deep_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def load_cfg(path, overrides=()):
    """YAML + --set overrides; then the task's `task_overrides[task]` block is merged in and the --set overrides are
    applied again (so they win over the task defaults)."""
    from latact.llm_agent import set_dotted

    cfg = yaml.safe_load(open(path))

    def apply():
        for kv in overrides:
            k, v = kv.split("=", 1)
            set_dotted(cfg, k, v)

    apply()
    deep_merge(cfg, (cfg.get("task_overrides") or {}).get(cfg.get("task", "relocate"), {}))
    apply()
    return cfg


# ------------------------------------------------------------------------------------------------ task specifics
class Task:
    """Sim access for one Adroit task: object point, scene parameters, demo-state reconstruction."""

    def __init__(self, name, u):
        self.name, self.u, m = name, u, u.model
        self.nu = m.nu                                   # hand joints = qpos[:nu] (actuator i drives joint i)
        names = [m.joint(i).name for i in range(self.nu)]
        self.slides = [i for i in range(self.nu) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_SLIDE]
        self.arm_rot = [i for i, n in enumerate(names) if n.startswith("ARR")]
        self.fingers = [i for i in range(self.nu) if i not in self.slides and i not in self.arm_rot]
        first, last = m.body("forearm").id, m.body("thdistal").id
        self.hand_bodies = set(range(first, last + 1))
        if name == "door":
            self.obj_bodies = {m.body("door").id, m.body("latch").id}
        else:
            self.obj_bodies = {u.obj_body_id}
        self.lo, self.hi = m.jnt_range[:, 0].copy(), m.jnt_range[:, 1].copy()

    # --- points
    def palm(self):
        u = self.u
        return u.data.site_xpos[u.grasp_site_id if self.name == "door" else u.S_grasp_site_id].copy()

    def obj(self):
        u = self.u
        if self.name == "door":
            return u.data.site_xpos[u.handle_site_id].copy()
        return u.data.xpos[u.obj_body_id].copy()

    def hinge(self):
        return float(self.u.data.qpos[self.u.door_hinge_addrs])

    def latch(self):
        return float(self.u.data.qpos[-1])

    # --- scene parameters (model.body_pos entries that the env randomizes)
    def get_scene(self):
        u, m = self.u, self.u.model
        if self.name == "relocate":
            return dict(obj_pos=m.body_pos[u.obj_body_id].copy())
        if self.name == "door":
            return dict(door_body_pos=m.body_pos[u.door_body_id].copy())
        return dict(board_pos=m.body_pos[u.target_body_id].copy())

    def set_state(self, q, scene, target_pos=None):
        u, m = self.u, self.u.model
        if self.name == "relocate":
            m.body_pos[u.obj_body_id] = scene["obj_pos"]
            if target_pos is not None:
                m.site_pos[u.target_obj_site_id] = target_pos
        elif self.name == "door":
            m.body_pos[u.door_body_id] = scene["door_body_pos"]
        else:
            m.body_pos[u.target_body_id] = scene["board_pos"]
        u.set_state(q, np.zeros(m.nv))

    def shift_object(self, q, scene, r):
        """Move the object by world offset r (the part of the palm offset the arm slides can't realize, negated)."""
        if self.name == "door":
            scene["door_body_pos"] = scene["door_body_pos"] + r
        elif self.name == "hammer":
            q[27:29] += r[:2]                            # OBJTx, OBJTy (world-aligned slides); keep it on the table
        return q, scene

    # --- demo frames
    def event_index(self, O):
        """Index of the demo event the start frames are counted back from, from the std observations O (T, obs)."""
        if self.name == "door":
            return int(np.argmax(O[:, 27] > 0.1))         # latch starts turning
        z = O[:, 38]                                       # hammer z
        return int(np.argmax(z > z[0] + 0.01))

    def rebuild(self, o, q_prev=None):
        """Door / hammer: sim state from one std observation. Returns (qpos, scene, reconstruction error)."""
        u, m = self.u, self.u.model
        q = np.zeros(m.nq)
        if self.name == "door":
            q[1:28], q[29], q[28] = o[0:27], o[27], o[28]
            scene = self.get_scene()
            self.set_state(q, scene)
            scene["door_body_pos"] = scene["door_body_pos"] + (o[32:35] - self.obj())
            self.set_state(q, scene)
            p0 = self.palm()
            q1 = q.copy()
            q1[0] = 0.05
            self.set_state(q1, scene)
            a = (self.palm() - p0) / 0.05
            q[0] = float(a @ (o[29:32] - p0) / (a @ a))
            self.set_state(q, scene)
            err = max(np.abs(self.palm() - o[29:32]).max(), np.abs(self.obj() - o[32:35]).max())
            return q, scene, err
        # hammer
        from gymnasium_robotics.utils.rotations import euler2mat
        from scipy.optimize import least_squares

        q[:27] = o[:27]
        scene = self.get_scene()
        self.set_state(q, scene)
        scene["board_pos"] = scene["board_pos"] + (o[42:45] - u.data.site_xpos[u.target_obj_site_id])
        R_t = euler2mat(o[39:42])

        def res(x):
            q[27:33] = x
            self.set_state(q, scene)
            R = u.data.xmat[u.obj_body_id].reshape(3, 3)
            return np.concatenate([u.data.xpos[u.obj_body_id] - o[36:39], 0.1 * (R - R_t).ravel()])

        x0 = q_prev[27:33] if q_prev is not None else np.zeros(6)
        x = least_squares(res, x0, xtol=1e-10, ftol=1e-10).x
        q[27:33] = x
        self.set_state(q, scene)
        err = max(np.abs(self.obj() - o[36:39]).max(), np.abs(self.palm() - o[33:36]).max(),
                  np.abs(u.data.site_xpos[u.target_obj_site_id] - o[42:45]).max())
        return q, scene, err


class StartSampler:
    """Pre-grasp frames from the human demos -> perturbed start states."""

    def __init__(self, sc, task, cache_dir=None, frames=None):
        self.sc, self.task, self.u = sc, task, task.u
        self.frames = frames if frames is not None else self.demo_frames(sc, task, cache_dir)

    @staticmethod
    def demo_frames(sc, task, cache_dir=None):
        """Per demo: list of (qpos, scene, demo palm-object distance, demo, back), ordered by `back`."""
        from latact.llm_agent import demo_states, resolve

        u = task.u
        d = np.load(resolve(sc["demos"], cache_dir))
        ep = d["episode"]
        frames, errs = [], []
        for k in np.unique(ep):
            idx = np.where(ep == k)[0]
            fr = []
            if task.name == "relocate":
                qs, objs, palms = [], [], []
                for _ in demo_states("relocate", d, idx, u):
                    qs.append(u.data.qpos.copy())
                    objs.append(task.obj())
                    palms.append(task.palm())
                objs = np.array(objs)
                ev = int(np.argmax(objs[:, 2] > objs[0, 2] + 0.01))
                scene = task.get_scene()
                for b in range(sc["back_min"], sc["back_max"] + 1):
                    i = max(ev - b, 0)
                    dist = np.linalg.norm(palms[i] - objs[i])
                    if dist <= sc["max_demo_dist"]:
                        fr.append((qs[i], scene, dist, int(k), b))
            else:
                O = d["feat_std"][idx].astype(np.float64)
                ev = task.event_index(O)
                q_prev = None
                for b in range(sc["back_min"], sc["back_max"] + 1):
                    i = max(ev - b, 0)
                    q, scene, err = task.rebuild(O[i], q_prev)
                    q_prev = q
                    errs.append(err)
                    dist = np.linalg.norm(task.palm() - task.obj())
                    if dist <= sc["max_demo_dist"] and err < 0.01:
                        fr.append((q, scene, dist, int(k), b))
            if fr:
                frames.append(fr)
        msg = f" (state rebuilt from obs: max error {np.max(errs) * 1000:.1f} mm)" if errs else ""
        print(f"StartSampler[{task.name}]: {sum(map(len, frames))} candidate frames from {len(frames)} demos{msg}",
              flush=True)
        return frames

    def penetration(self):
        """Deepest penetration (m, >= 0) between a hand geom and anything that isn't the hand."""
        m, dat, hb, worst = self.u.model, self.u.data, self.task.hand_bodies, 0.0
        for c in dat.contact[: dat.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in hb) != (b2 in hb):
                worst = max(worst, -c.dist)
        return worst

    def sample(self, rng, target_pos=None, level=1.0):
        """Loads a perturbed start state into the sim. Returns info about it.
        level in [0, 1] (curriculum difficulty) scales the perturbations and how early in the demo the start frame
        may be: level 1 = the configured values; level 0 = the demo frame closest to the event, no perturbation."""
        sc, task = self.sc, self.task
        p = {k: v * level if k in ("palm_pos_std", "palm_down_max", "arm_rot_std", "finger_std") else v
             for k, v in sc["perturb"].items()}
        S = task.slides
        for attempt in range(200):
            fr = self.frames[rng.integers(len(self.frames))]
            n_ok = sum(b <= sc["back_min"] + level * (sc["back_max"] - sc["back_min"]) for *_, b in fr)
            q, scene, dist, k, back = fr[rng.integers(max(n_ok, 1))]
            q, scene = q.copy(), {kk: v.copy() for kk, v in scene.items()}
            task.set_state(q, scene, target_pos)
            # palm Jacobian w.r.t. the arm slides (numeric; slides act as translations)
            p0 = task.palm()
            J = np.zeros((3, len(S)))
            for j, s in enumerate(S):
                q1 = q.copy()
                q1[s] += 0.01
                task.set_state(q1, scene, target_pos)
                J[:, j] = (task.palm() - p0) / 0.01
            # 2. relocate: rigidly move ball + hand so the ball lands in the env's own range
            if task.name == "relocate" and sc.get("randomize_object"):
                new = scene["obj_pos"].copy()
                new[0] = rng.uniform(*sc["object_x"])
                new[1] = rng.uniform(*sc["object_y"])
                q[S] += np.linalg.lstsq(J, new - scene["obj_pos"], rcond=None)[0]
                scene["obj_pos"] = new
            # 3. perturb the hand relative to the object
            dpos = rng.normal(0, p["palm_pos_std"], 3)
            dpos[2] = np.clip(dpos[2], -p["palm_down_max"], None)   # don't push the hand down into the table
            if S:
                dq = np.linalg.lstsq(J, dpos, rcond=None)[0]
                q[S] += dq
                resid = dpos - J @ dq
            else:
                resid = dpos
            q, scene = task.shift_object(q, scene, -resid)
            q[task.arm_rot] += rng.normal(0, p["arm_rot_std"], len(task.arm_rot))
            q[task.fingers] += rng.normal(0, p["finger_std"], len(task.fingers))
            if np.any(q[S] < task.lo[S]) or np.any(q[S] > task.hi[S]):
                continue
            q[:task.nu] = np.clip(q[:task.nu], task.lo[:task.nu], task.hi[:task.nu])
            if task.name == "relocate":
                q[30:] = 0.0                                         # ball at rest on its anchor
            task.set_state(q, scene, target_pos)
            pen = self.penetration()
            if pen <= p["max_penetration"]:
                return dict(demo=k, back=back, level=level, attempts=attempt + 1, penetration=pen, demo_dist=dist,
                            palm_obj=float(np.linalg.norm(task.palm() - task.obj())), dpos=dpos)
        raise RuntimeError("StartSampler: no valid start state in 200 attempts (perturbations too large?)")


class GraspEnv:
    """One env. step(actions (n, act_dim) in [-1, 1]) executes n env steps (one decoded chunk) and returns
    (obs, cond, summed reward, terminated, truncated, info). obs = features[obs_mode] + [t / T]; cond =
    features[cond_mode] for a conditional decoder (empty for cond=none)."""

    def __init__(self, cfg, render=False, seed=0, frames=None, cond_mode="none"):
        ec = cfg["env"]
        self.cfg, self.ec = cfg, ec
        self.name = cfg.get("task", "relocate")
        self.env = make_env(self.name, ec["obs_mode"], cond_mode, render=render, max_episode_steps=10 ** 6)
        self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        self.task = Task(self.name, self.u)
        self.sampler = StartSampler(cfg["start"], self.task, cfg.get("cache_dir"), frames)
        self.rng = np.random.default_rng(seed)
        self.level = 1.0                      # curriculum difficulty (set by the trainer)
        self.T = ec["episode_steps"]

    def _obs(self):
        f = self.env._out(self.u._get_obs().astype(np.float32))
        return np.concatenate([f["policy"], [np.float32(self.t / self.T)]]), f["cond"]

    def obj(self):
        return self.task.obj()

    def palm(self):
        return self.task.palm()

    def hand_obj_contacts(self):
        m, dat, hb, ob = self.u.model, self.u.data, self.task.hand_bodies, self.task.obj_bodies
        bodies = set()
        for c in dat.contact[: dat.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in ob and b2 in hb:
                bodies.add(b2)
            elif b2 in ob and b1 in hb:
                bodies.add(b1)
        return len(bodies)

    def set_level(self, level):
        self.level = float(level)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        tgt = None
        if self.name == "relocate":
            tgt = np.array([self.rng.uniform(-0.2, 0.2), self.rng.uniform(-0.2, 0.2), self.rng.uniform(0.15, 0.35)])
        cc = self.cfg.get("curriculum") or {}
        level = self.level
        if cc.get("enabled") and self.rng.random() < cc.get("easier_frac", 0.0):
            level = self.rng.uniform(0, level)    # replay easier starts so the close-range grasp isn't forgotten
        self.start = self.sampler.sample(self.rng, tgt, level)
        # time limit grows with the start distance: base + steps_per_cm * palm-object (cm), capped
        ec = self.ec
        extra = ec.get("steps_per_cm", 0) * 100 * self.start["palm_obj"]
        self.T = int(min(ec["episode_steps"] + round(extra), ec.get("max_episode_steps") or 10 ** 9))
        self.start["T"] = self.T
        self.env.prev = None
        self.t = 0
        self.obj_z0 = self.obj()[2]
        self.ok_steps = 0
        return self._obs(), dict(self.start)

    def reward(self):
        rc, ec = self.cfg["reward"], self.ec
        d = np.linalg.norm(self.palm() - self.obj())
        n_c = self.hand_obj_contacts()
        near = d < ec["max_palm_obj_dist"]
        r = -rc["palm_obj_dist"] * d + rc["contacts"] * min(n_c, rc["contacts_cap"]) / rc["contacts_cap"]
        if self.name == "door":
            latch, hinge = self.task.latch(), self.task.hinge()
            ok = hinge > ec["open_success"]
            r += (rc["latch"] * np.clip(latch / ec["latch_open"], 0, 1)
                  + rc["hinge"] * np.clip(hinge / ec["open_success"], 0, 1) + rc["success_bonus"] * ok)
            return r, dict(palm_obj=d, contacts=n_c, latch=latch, hinge=hinge, ok=float(ok), obj_height=0.0)
        h = self.obj()[2] - self.obj_z0
        ok = h > ec["lift_success_height"] and near
        r += rc["height"] * np.clip(h, 0, ec["lift_height"]) / ec["lift_height"] * near + rc["success_bonus"] * ok
        return r, dict(palm_obj=d, contacts=n_c, obj_height=h, ok=float(ok))

    def step(self, actions):
        actions = np.atleast_2d(np.asarray(actions, np.float64))
        R, info, term, trunc = 0.0, {}, False, False
        for a in actions:
            self.env.step(np.clip(a, -1, 1))
            self.t += 1
            r, info = self.reward()
            R += r
            self.ok_steps += info["ok"]
            if self.name != "door" and self.obj()[2] < self.ec["drop_z"]:
                term = True
                R -= self.cfg["reward"]["drop_penalty"]
            trunc = self.t >= self.T
            if term or trunc:
                break
        info["success"] = float(self.ok_steps >= self.ec["success_steps"] and info["ok"] > 0)
        info["ok_steps"] = self.ok_steps
        info["level"], info["T"], info["start_dist"] = self.start["level"], self.T, self.start["palm_obj"]
        obs, cond = self._obs()
        return obs, cond, R, term, trunc, info


# ---------------------------------------------------------------------------------------------- visualization
def close_camera(env, distance=0.55, azimuth=135.0, elevation=-25.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = env.obj() + np.array([0, 0, 0.03])
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


VIEW = {"relocate": dict(close=(0.55, 135, -25), far=(1.3, 90, -30)),
        "hammer": dict(close=(0.55, 135, -25), far=(1.3, 90, -30)),
        "door": dict(close=(0.7, 45, -25), far=(1.2, 90, -35))}


def visualize(cfg, out, n=16, seed=0, size=320, level=1.0):
    """Grid of sampled start states (close-up + overview per sample) and start-distribution plots."""
    from PIL import Image, ImageDraw
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = GraspEnv(cfg, seed=seed)
    env.set_level(level)
    name, on = env.name, OBJ_NAME[env.name]
    r = mujoco.Renderer(env.u.model, size, size)
    cols = 4
    rows = int(np.ceil(n / cols))
    grid = Image.new("RGB", (cols * size, rows * 2 * size), "white")
    for i in range(n):
        _, info = env.reset(seed=seed * 100000 + i)
        for j, cam in enumerate([close_camera(env, *VIEW[name]["close"]), close_camera(env, *VIEW[name]["far"])]):
            r.update_scene(env.u.data, camera=cam)
            img = Image.fromarray(r.render())
            if j == 0:
                ImageDraw.Draw(img).text((6, 6), f"#{i} demo {info['demo']} back {info['back']}\n"
                                         f"palm-{on} {info['palm_obj'] * 100:.1f} cm, T={info['T']}\n"
                                         f"offset {np.round(info['dpos'] * 100, 1)} cm", fill=(255, 255, 255))
            grid.paste(img, ((i % cols) * size, ((i // cols) * 2 + j) * size))
    grid.save(out)

    stats = []
    for i in range(400):
        _, info = env.reset(seed=seed * 100000 + 1000 + i)
        stats.append((env.obj(), env.palm(), info))
    B = np.array([s[0] for s in stats])
    P = np.array([s[1] for s in stats])
    D = np.array([s[2]["palm_obj"] for s in stats])
    A = np.array([s[2]["attempts"] for s in stats])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].scatter(B[:, 0], B[:, 1], s=8, label=on)
    ax[0].scatter(P[:, 0], P[:, 1], s=8, alpha=0.6, label="palm")
    ax[0].set(title="Start positions (top view, world xy, m)", xlabel="x", ylabel="y", aspect="equal")
    ax[0].legend()
    rel = P - B
    ax[1].scatter(rel[:, 0] * 100, rel[:, 2] * 100, s=8, c=rel[:, 1] * 100, cmap="coolwarm")
    ax[1].set(title=f"Palm relative to {on} (cm): x vs z, colour = y", xlabel="dx", ylabel="dz", aspect="equal")
    ax[2].hist(D * 100, 30)
    ax[2].set(title=f"Palm-{on} distance (cm), level {level}, mean episode {np.mean([s[2]['T'] for s in stats]):.0f} steps",
              xlabel="cm")
    fig.suptitle(name)
    fig.tight_layout()
    stats_png = out.replace(".png", "_stats.png")
    fig.savefig(stats_png, dpi=110)
    print(f"saved {out} and {stats_png}; palm-{on} {D.mean() * 100:.1f} +- {D.std() * 100:.1f} cm, "
          f"attempts/sample {A.mean():.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="latact/configs/grasp_rl.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--viz", default="runs_grasp/starts.png")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=1.0, help="curriculum level of the starts (1 = full perturbations)")
    a = ap.parse_args()
    import os

    os.makedirs(os.path.dirname(a.viz) or ".", exist_ok=True)
    visualize(load_cfg(a.config, a.set), a.viz, a.n, a.seed, level=a.level)
