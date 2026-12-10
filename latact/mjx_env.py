"""GPU (MJX / MuJoCo-Warp) port of AdroitHand{Relocate,Pen,Door,Hammer}-v1 (4096 envs share one compiled model).

Matches the CPU env (latact/envs.py) definition-for-definition:
  * same MjModel (incl. gymnasium-robotics' actuator gain/bias overrides), frame_skip=5, 200-step episodes
  * same reset distribution
      relocate: object xy ~ U([-.15,.15] x [-.15,.3]), target ~ U([-.2,.2] x [-.2,.2] x [.15,.35])
      pen     : target euler (U(-1,1), U(-1,1), 0)
      door    : door frame position ~ U([-.3,-.2] x [.25,.35] x [.252,.35])
      hammer  : nail board height ~ U(.1, .25)
  * same obs / dense reward (relocate, door, hammer: DAPG reward with the sign fix) / success / feature variants
Per-episode randomization lives in the state instead of the model so every env shares one model:
  relocate: object anchor offset is put into the (unlimited, spring-free, world-aligned) object slide joints;
            target position is used directly in obs/reward (the target site has no physics).
  pen     : target orientation is used directly in obs/reward; the target pen's one collidable geom stays at
            its default orientation (it sits 20 cm from the hand; see validate_mjx for contact frequency).
  door / hammer: the door frame / nail board become mocap bodies whose position is set per env at reset.
Validated against the CPU env by latact/validate_mjx.py (relocate, pen) and scripts/validate_door_hammer.py (door, hammer).
"""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx

from latact.envs import DT, HAND_DIM, make_env, touch_adr

# door / hammer: the per-episode randomized body (door frame / nail board) is turned into a mocap body on the GPU
# model, so its position lives in per-env data.mocap_pos (state, `anchor`) and every env shares one model.
MOCAP_BODY = {"door": "frame", "hammer": "nail_board"}


@struct.dataclass
class EnvState:
    data: mjx.Data
    goal: jax.Array  # relocate: target pos (3) | pen: target quat (4)
    anchor: jax.Array  # relocate: object anchor offset in slide joints (3) | pen: zeros
    t: jax.Array
    prev_std: jax.Array
    key: jax.Array


def euler2quat(e):  # gymnasium_robotics.utils.rotations.euler2quat
    ai, aj, ak = e[..., 2] / 2, -e[..., 1] / 2, e[..., 0] / 2
    si, sj, sk = jnp.sin(ai), jnp.sin(aj), jnp.sin(ak)
    ci, cj, ck = jnp.cos(ai), jnp.cos(aj), jnp.cos(ak)
    cc, cs, sc, ss = ci * ck, ci * sk, si * ck, si * sk
    return jnp.stack([cj * cc + sj * ss, cj * cs - sj * sc, -(cj * ss + sj * cc), cj * sc - sj * cs], -1)


def quat2euler(q):  # gymnasium_robotics.utils.rotations.quat2euler (mat2euler(quat2mat(q)))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    s = 2.0 / jnp.sum(q * q, -1)
    X, Y, Z = x * s, y * s, z * s
    wX, wY, wZ, xX, xY, xZ, yY, yZ, zZ = w * X, w * Y, w * Z, x * X, x * Y, x * Z, y * Y, y * Z, z * Z
    m00, m01, m02 = 1.0 - (yY + zZ), xY - wZ, xZ + wY
    m10, m11, m12 = xY + wZ, 1.0 - (xX + zZ), yZ - wX
    m22 = 1.0 - (xX + yY)
    cy = jnp.sqrt(m22 * m22 + m12 * m12)
    c = cy > 16 * np.finfo(np.float64).eps
    e2 = jnp.where(c, -jnp.arctan2(m01, m00), -jnp.arctan2(-m10, m11))
    e1 = -jnp.arctan2(-m02, cy)
    e0 = jnp.where(c, -jnp.arctan2(m12, m22), 0.0)
    return jnp.stack([e0, e1, e2], -1)


def quat_zaxis(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


class AdroitMJX:
    def __init__(self, task, n_envs, obs_mode="std", cond_mode="none", impl="warp", horizon=200,
                 nacon_per_env=64, naccd_per_env=8, njmax=256, graph_mode=None):
        cpu = make_env(task).unwrapped
        m = cpu.model
        if task in MOCAP_BODY:
            spec = mujoco.MjSpec.from_file(cpu.fullpath)
            spec.body(MOCAP_BODY[task]).mocap = True
            m2 = spec.compile()
            assert (m2.nbody, m2.nq, m2.nv, m2.nu, m2.nsensordata) == (m.nbody, m.nq, m.nv, m.nu, m.nsensordata)
            m2.actuator_gainprm[:] = m.actuator_gainprm
            m2.actuator_biasprm[:] = m.actuator_biasprm
            m = m2
            self.mocap_id = int(m.body_mocapid[m.body(MOCAP_BODY[task]).id])
            self.mocap_default = np.asarray(m.body_pos[m.body(MOCAP_BODY[task]).id], np.float32)
        self.task, self.N, self.horizon, self.impl = task, n_envs, horizon, impl
        self.obs_mode, self.cond_mode = obs_mode, cond_mode
        self.m = m
        gkw = {}
        if graph_mode is not None:
            import warp as wp
            gkw["graph_mode"] = getattr(wp.JaxCallableGraphMode, graph_mode)
        self.mx = mjx.put_model(m, impl=impl, **gkw)
        self.act_mean = jnp.asarray(m.actuator_ctrlrange.mean(1), jnp.float32)
        self.act_rng = jnp.asarray(0.5 * (m.actuator_ctrlrange[:, 1] - m.actuator_ctrlrange[:, 0]), jnp.float32)
        self.init_qpos = jnp.asarray(cpu.init_qpos, jnp.float32)
        if task == "door":
            self.grasp, self.handle, self.hinge = cpu.grasp_site_id, cpu.handle_site_id, int(cpu.door_hinge_addrs)
        else:
            self.grasp, self.obj = cpu.S_grasp_site_id, cpu.obj_body_id
        if task == "hammer":
            self.tool, self.nail, self.nail_goal = cpu.tool_site_id, cpu.target_obj_site_id, cpu.goal_site_id
            self.nail_sensor = cpu._model_names.sensor_name2id["S_nail"]  # gymnasium indexes sensordata by sensor id
        self.touch = jnp.asarray(touch_adr(m))
        self.act_dim, self.H = m.nu, HAND_DIM[task]
        if task == "pen":
            self.obj_t, self.obj_b = cpu.obj_t_site_id, cpu.obj_b_site_id
            self.desired_pos = jnp.asarray(m.site_pos[cpu.eps_ball_site_id], jnp.float32)  # parent = world
            self.pen_len = float(np.linalg.norm(m.site_pos[cpu.obj_t_site_id] - m.site_pos[cpu.obj_b_site_id]))
        kw = dict(naconmax=n_envs * nacon_per_env, naccdmax=n_envs * naccd_per_env, njmax=njmax) if impl == "warp" else {}
        self._make = lambda _: mjx.make_data(m, impl=impl, **kw)
        self._step1 = jax.vmap(mjx.step, in_axes=(None, 0))
        self._fwd = jax.vmap(mjx.forward, in_axes=(None, 0))

    # ---------------- observation / reward ----------------
    def std_obs(self, d, goal):
        qpos = d.qpos
        if self.task == "door":
            palm, handle, door = d.site_xpos[:, self.grasp], d.site_xpos[:, self.handle], qpos[:, self.hinge: self.hinge + 1]
            return jnp.concatenate([qpos[:, 1:-2], qpos[:, -1:], door, palm, handle, palm - handle,
                                    jnp.where(door > 1.0, 1.0, -1.0)], -1)
        if self.task == "hammer":
            imp = jnp.clip(d.sensordata[:, self.nail_sensor: self.nail_sensor + 1], -1.0, 1.0)
            return jnp.concatenate([qpos[:, :-6], jnp.clip(d.qvel[:, -6:], -1.0, 1.0), d.site_xpos[:, self.grasp],
                                    d.xpos[:, self.obj], quat2euler(d.xquat[:, self.obj]), d.site_xpos[:, self.nail], imp], -1)
        if self.task == "relocate":
            palm, obj = d.site_xpos[:, self.grasp], d.xpos[:, self.obj]
            return jnp.concatenate([qpos[:, :30], palm - obj, palm - goal, obj - goal], -1)
        obj_pos, obj_vel = d.xpos[:, self.obj], d.qvel[:, -6:]
        obj_or = (d.site_xpos[:, self.obj_t] - d.site_xpos[:, self.obj_b]) / self.pen_len
        des_or = quat_zaxis(goal)
        return jnp.concatenate([qpos[:, :24], obj_pos, obj_vel, obj_or, des_or, obj_pos - self.desired_pos, obj_or - des_or], -1)

    def reward(self, d, goal):
        if self.task == "door":  # DAPG door reward with the palm-handle sign fix (see envs.door_reward)
            g = d.qpos[:, self.hinge]
            r = -0.1 * jnp.linalg.norm(d.site_xpos[:, self.grasp] - d.site_xpos[:, self.handle], axis=-1)
            r += -0.1 * (g - 1.57) ** 2 - 1e-5 * jnp.sum(d.qvel ** 2, -1)
            r += 2.0 * (g > 0.2) + 8.0 * (g > 1.0) + 10.0 * (g > 1.35)
            return r, (g >= 1.35).astype(jnp.float32)
        if self.task == "hammer":  # DAPG hammer reward with the palm-hammer sign fix (see envs.hammer_reward)
            ham, palm = d.xpos[:, self.obj], d.site_xpos[:, self.grasp]
            head, nail = d.site_xpos[:, self.tool], d.site_xpos[:, self.nail]
            g = jnp.linalg.norm(nail - d.site_xpos[:, self.nail_goal], axis=-1)
            r = -0.1 * jnp.linalg.norm(palm - ham, axis=-1) - jnp.linalg.norm(head - nail, axis=-1) - 10 * g
            r -= 1e-2 * jnp.linalg.norm(d.qvel, axis=-1)
            r += 2.0 * ((ham[:, 2] > 0.04) & (head[:, 2] > 0.04))
            r += 25.0 * (g < 0.02) + 75.0 * (g < 0.01)
            return r, (g < 0.01).astype(jnp.float32)
        if self.task == "relocate":
            palm, obj = d.site_xpos[:, self.grasp], d.xpos[:, self.obj]
            dist = jnp.linalg.norm(obj - goal, axis=-1)
            r = -0.1 * jnp.linalg.norm(palm - obj, axis=-1)
            lifted = obj[:, 2] > 0.04
            r += lifted * (1.0 - 0.5 * jnp.linalg.norm(palm - goal, axis=-1) - 0.5 * dist)
            r += 10.0 * (dist < 0.1) + 20.0 * (dist < 0.05)
            return r, (dist < 0.1).astype(jnp.float32)
        obj_pos = d.xpos[:, self.obj]
        obj_or = (d.site_xpos[:, self.obj_t] - d.site_xpos[:, self.obj_b]) / self.pen_len
        dist = jnp.linalg.norm(obj_pos - self.desired_pos, axis=-1)
        sim = jnp.sum(obj_or * quat_zaxis(goal), -1)
        r = -dist + sim + 10.0 * ((dist < 0.075) & (sim > 0.9)) + 50.0 * ((dist < 0.075) & (sim > 0.95))
        r -= 5.0 * (obj_pos[:, 2] < 0.075)
        return r, ((dist < 0.075) & (sim > 0.95)).astype(jnp.float32)

    def features(self, std, prev_std, d, anchor):
        vel = jnp.zeros_like(std) if prev_std is None else (std - prev_std) / DT
        qpos = d.qpos.at[:, 30:33].add(-anchor) if self.task == "relocate" else d.qpos
        touch = jnp.log1p(jnp.maximum(d.sensordata[:, self.touch], 0.0))
        if self.task == "relocate":
            proprio = jnp.concatenate([std[:, :30], std[:, 33:36]], -1)
        elif self.task == "door":
            proprio = std[:, :27]
        elif self.task == "hammer":
            proprio = jnp.concatenate([std[:, :26], std[:, 42:45]], -1)
        else:
            proprio = jnp.concatenate([std[:, :24], std[:, 36:39]], -1)
        return {
            "none": jnp.zeros((std.shape[0], 0)),
            "hand": std[:, : self.H],
            "proprio": proprio,
            "std": std,
            "priv_approx": jnp.concatenate([std, vel], -1),
            "priv": jnp.concatenate([std, qpos, d.qvel, touch], -1),
        }

    def _out(self, f):
        return f[self.obs_mode], f[self.cond_mode]

    # ---------------- reset / step ----------------
    def _sample(self, keys):
        n = keys.shape[0]
        k1, k2 = jax.vmap(jax.random.split, out_axes=1)(keys)
        if self.task == "relocate":
            lo, hi = jnp.array([-0.15, -0.15]), jnp.array([0.15, 0.3])
            obj_xy = jax.vmap(lambda k: jax.random.uniform(k, (2,), minval=lo, maxval=hi))(k1)
            lo, hi = jnp.array([-0.2, -0.2, 0.15]), jnp.array([0.2, 0.2, 0.35])
            goal = jax.vmap(lambda k: jax.random.uniform(k, (3,), minval=lo, maxval=hi))(k2)
            anchor = jnp.concatenate([obj_xy, jnp.zeros((n, 1))], -1)
        elif self.task == "door":  # door frame position (mocap)
            lo, hi = jnp.array([-0.3, 0.25, 0.252]), jnp.array([-0.2, 0.35, 0.35])
            anchor = jax.vmap(lambda k: jax.random.uniform(k, (3,), minval=lo, maxval=hi))(k1)
            goal = jnp.zeros((n, 3))
        elif self.task == "hammer":  # nail board position (mocap): z ~ U(0.1, 0.25)
            z = jax.vmap(lambda k: jax.random.uniform(k, (), minval=0.1, maxval=0.25))(k1)
            anchor = jnp.tile(jnp.asarray(self.mocap_default), (n, 1)).at[:, 2].set(z)
            goal = jnp.zeros((n, 3))
        else:
            eul = jax.vmap(lambda k: jax.random.uniform(k, (2,), minval=-1, maxval=1))(k1)
            goal = euler2quat(jnp.concatenate([eul, jnp.zeros((n, 1))], -1))
            anchor = jnp.zeros((n, 3))
        return goal, anchor

    def init_data(self, qpos, qvel, anchor=None):
        d = jax.vmap(self._make)(jnp.arange(qpos.shape[0]))
        d = d.replace(qpos=qpos.astype(jnp.float32), qvel=qvel.astype(jnp.float32))
        if self.task in MOCAP_BODY and anchor is not None:
            d = d.replace(mocap_pos=d.mocap_pos.at[:, self.mocap_id].set(anchor.astype(jnp.float32)))
        return self._fwd(self.mx, d)

    def reset_qpos(self, anchor):
        q = jnp.tile(self.init_qpos, (anchor.shape[0], 1))
        return q.at[:, 30:33].add(anchor) if self.task == "relocate" else q

    def reset(self, key):
        keys = jax.random.split(key, self.N + 1)
        goal, anchor = self._sample(keys[1:])
        qpos = self.reset_qpos(anchor)
        d = self.init_data(qpos, jnp.zeros_like(qpos), anchor)
        std = self.std_obs(d, goal)
        st = EnvState(d, goal, anchor, jnp.zeros(self.N, jnp.int32), std, keys[1:])
        return st, self._out(self.features(std, None, d, anchor))

    def physics(self, d, a):
        d = d.replace(ctrl=self.act_mean + jnp.clip(a, -1, 1) * self.act_rng)
        return jax.lax.fori_loop(0, 5, lambda i, d: self._step1(self.mx, d), d)

    def step(self, st, a):
        """Returns new_state, (policy_obs, cond), reward, done, success, final_policy_obs (pre-reset)."""
        d = self.physics(st.data, a)
        std = self.std_obs(d, st.goal)
        r, succ = self.reward(d, st.goal)
        t = st.t + 1
        done = t >= self.horizon
        pol, cond = self._out(self.features(std, st.prev_std, d, st.anchor))
        # auto-reset finished envs
        keys = jax.vmap(jax.random.split)(st.key)
        goal_r, anchor_r = self._sample(keys[:, 0])
        qpos_r = self.reset_qpos(anchor_r)
        d_r = self.init_data(qpos_r, jnp.zeros_like(qpos_r), anchor_r)
        std_r = self.std_obs(d_r, goal_r)
        pol_r, cond_r = self._out(self.features(std_r, None, d_r, anchor_r))
        sel = lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y) if hasattr(x, "ndim") and x.ndim and x.shape[0] == self.N else y
        new = EnvState(jax.tree.map(sel, d_r, d), sel(goal_r, st.goal), sel(anchor_r, st.anchor),
                       jnp.where(done, 0, t), sel(std_r, std), keys[:, 1])
        return new, (sel(pol_r, pol), sel(cond_r, cond)), r, done, succ, pol
