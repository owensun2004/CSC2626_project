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
  door/hammer: frame/board body positions are batched model inputs, including collisions.
  pen     : target orientation is used directly in obs/reward; the target pen's one collidable geom stays at
            its default orientation (it sits 20 cm from the hand; see validate_mjx for contact frequency).
Validated against the CPU env by latact/validate_mjx.py (relocate, pen) and scripts/validate_door_hammer.py (door, hammer).
"""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx

from latact.envs import DT, HAND_DIM, make_env, touch_adr


@struct.dataclass
class EnvState:
    data: mjx.Data
    goal: jax.Array  # relocate: target pos (3) | pen: target quat (4)
    anchor: jax.Array  # relocate: offset (3); door/hammer: fixture position (3); pen: target quaternion (4)
    t: jax.Array
    prev_std: jax.Array
    key: jax.Array


def euler2quat(e):  # gymnasium_robotics.utils.rotations.euler2quat
    ai, aj, ak = e[..., 2] / 2, -e[..., 1] / 2, e[..., 0] / 2
    si, sj, sk = jnp.sin(ai), jnp.sin(aj), jnp.sin(ak)
    ci, cj, ck = jnp.cos(ai), jnp.cos(aj), jnp.cos(ak)
    cc, cs, sc, ss = ci * ck, ci * sk, si * ck, si * sk
    return jnp.stack([cj * cc + sj * ss, cj * cs - sj * sc, -(cj * ss + sj * cc), cj * sc - sj * cs], -1)


def quat_zaxis(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


class AdroitMJX:
    def __init__(self, task, n_envs, obs_mode="std", cond_mode="none", impl="warp", horizon=200,
                 nacon_per_env=64, naccd_per_env=8, njmax=256, graph_mode=None):
        cpu = make_env(task).unwrapped
        m = cpu.model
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
        self.grasp = cpu.grasp_site_id if task == "door" else cpu.S_grasp_site_id
        self.obj = getattr(cpu, "obj_body_id", -1)
        self.touch = jnp.asarray(touch_adr(m))
        self.act_dim, self.H = m.nu, HAND_DIM[task]
        if task == "door":
            self.handle, self.hinge = cpu.handle_site_id, cpu.door_hinge_addrs
            self.fixture = cpu.door_body_id
        elif task == "hammer":
            self.tool, self.nail, self.nail_goal = cpu.tool_site_id, cpu.target_obj_site_id, cpu.goal_site_id
            # Preserve Gymnasium/D4RL's scalar sensor indexing for standard obs.
            self.impact = cpu._model_names.sensor_name2id["S_nail"]
            self.fixture = cpu.target_body_id
        if task in ["door", "hammer"]:
            self.fixture_pos = jnp.asarray(m.body_pos[self.fixture], jnp.float32)
            descendants = {self.fixture}
            for body in range(self.fixture + 1, m.nbody):
                if int(m.body_parentid[body]) in descendants:
                    descendants.add(body)
            self.fixture_static_geoms = np.array([
                i for i in range(m.ngeom)
                if int(m.geom_bodyid[i]) in descendants and m.body_weldid[m.geom_bodyid[i]] == 0
            ], dtype=np.int32)
        if task == "pen":
            from mujoco.mjx._src import math as mjx_math
            self.target_body = cpu.target_obj_body_id
            assert int(m.body_parentid[self.target_body]) == 0
            self.target_quat = jnp.asarray(m.body_quat[self.target_body], jnp.float32)
            self.target_pos = jnp.asarray(m.body_pos[self.target_body], jnp.float32)
            self.target_geoms = np.flatnonzero(m.geom_bodyid == self.target_body)
            self.target_geom_pos = jnp.asarray(m.geom_pos[self.target_geoms], jnp.float32)
            self.target_geom_rot = jax.vmap(mjx_math.quat_to_mat)(jnp.asarray(m.geom_quat[self.target_geoms], jnp.float32))
            self.obj_t, self.obj_b = cpu.obj_t_site_id, cpu.obj_b_site_id
            self.desired_pos = jnp.asarray(m.site_pos[cpu.eps_ball_site_id], jnp.float32)  # parent = world
            self.pen_len = float(np.linalg.norm(m.site_pos[cpu.obj_t_site_id] - m.site_pos[cpu.obj_b_site_id]))
        kw = dict(naconmax=n_envs * nacon_per_env, naccdmax=n_envs * naccd_per_env, njmax=njmax) if impl == "warp" else {}
        self._make = lambda _: mjx.make_data(m, impl=impl, **kw)
        self._step1 = jax.vmap(lambda d, anchor: mjx.step(self._model(anchor), d))
        self._fwd = jax.vmap(lambda d, anchor: mjx.forward(self._model(anchor), d))
        cpu.close()

    def _model(self, anchor):
        if self.task in ["door", "hammer"]:
            return self.mx.replace(body_pos=self.mx.body_pos.at[self.fixture].set(anchor))
        if self.task == "pen":
            return self.mx.replace(body_quat=self.mx.body_quat.at[self.target_body].set(anchor))
        return self.mx

    def _anchors(self, n, anchor):
        if anchor is not None:
            return anchor
        base = self.fixture_pos if self.task in ["door", "hammer"] else self.target_quat if self.task == "pen" else jnp.zeros(3)
        return jnp.broadcast_to(base, (n, base.shape[0]))

    # ---------------- observation / reward ----------------
    def std_obs(self, d, goal):
        qpos = d.qpos
        if self.task == "relocate":
            palm, obj = d.site_xpos[:, self.grasp], d.xpos[:, self.obj]
            return jnp.concatenate([qpos[:, :30], palm - obj, palm - goal, obj - goal], -1)
        if self.task == "door":
            palm, handle = d.site_xpos[:, self.grasp], d.site_xpos[:, self.handle]
            angle = qpos[:, self.hinge:self.hinge + 1]
            return jnp.concatenate([qpos[:, 1:-2], qpos[:, -1:], angle, palm, handle, palm - handle,
                                    jnp.where(angle > 1.0, 1.0, -1.0)], -1)
        if self.task == "hammer":
            mat = d.xmat[:, self.obj].reshape(-1, 3, 3)
            cy = jnp.sqrt(mat[:, 2, 2] ** 2 + mat[:, 1, 2] ** 2)
            regular = cy > 4 * np.finfo(np.float64).eps
            rot = jnp.stack([jnp.where(regular, -jnp.arctan2(mat[:, 1, 2], mat[:, 2, 2]), 0.0),
                             jnp.arctan2(mat[:, 0, 2], cy),
                             jnp.where(regular, -jnp.arctan2(mat[:, 0, 1], mat[:, 0, 0]),
                                       -jnp.arctan2(-mat[:, 1, 0], mat[:, 1, 1]))], -1)
            return jnp.concatenate([qpos[:, :-6], jnp.clip(d.qvel[:, -6:], -1, 1),
                                    d.site_xpos[:, self.grasp], d.xpos[:, self.obj], rot,
                                    d.site_xpos[:, self.nail], jnp.clip(d.sensordata[:, self.impact:self.impact+1], -1, 1)], -1)
        obj_pos, obj_vel = d.xpos[:, self.obj], d.qvel[:, -6:]
        obj_or = (d.site_xpos[:, self.obj_t] - d.site_xpos[:, self.obj_b]) / self.pen_len
        des_or = quat_zaxis(goal)
        return jnp.concatenate([qpos[:, :24], obj_pos, obj_vel, obj_or, des_or, obj_pos - self.desired_pos, obj_or - des_or], -1)

    def reward(self, d, goal):
        if self.task == "door":
            angle = d.qpos[:, self.hinge]
            dist = jnp.linalg.norm(d.site_xpos[:, self.grasp] - d.site_xpos[:, self.handle], axis=-1)
            r = -0.1 * dist - 0.1 * (angle - 1.57) ** 2 - 1e-5 * jnp.sum(d.qvel**2, axis=-1)
            r += 2.0 * (angle > 0.2) + 8.0 * (angle > 1.0) + 10.0 * (angle > 1.35)
            return r, (angle >= 1.35).astype(jnp.float32)
        if self.task == "hammer":
            obj, palm = d.xpos[:, self.obj], d.site_xpos[:, self.grasp]
            head, nail, target = d.site_xpos[:, self.tool], d.site_xpos[:, self.nail], d.site_xpos[:, self.nail_goal]
            dist = jnp.linalg.norm(nail - target, axis=-1)
            r = -0.1 * jnp.linalg.norm(palm - obj, axis=-1) - jnp.linalg.norm(head - nail, axis=-1) - 10.0 * dist
            r -= 1e-2 * jnp.linalg.norm(d.qvel, axis=-1)
            r += 2.0 * ((obj[:, 2] > 0.04) & (head[:, 2] > 0.04))
            r += 25.0 * (dist < 0.020) + 75.0 * (dist < 0.010)
            return r, (dist < 0.010).astype(jnp.float32)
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
        if self.task in ["door", "hammer"]:
            hand = d.qpos[:, :self.H]
            proprio = jnp.concatenate([hand, anchor], -1)
        elif self.task == "relocate":
            hand = std[:, :self.H]
            proprio = jnp.concatenate([std[:, :30], std[:, 33:36]], -1)
        else:
            hand = std[:, :self.H]
            proprio = jnp.concatenate([std[:, :24], std[:, 36:39]], -1)
        return {
            "none": jnp.zeros((std.shape[0], 0)),
            "hand": hand,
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
        elif self.task == "pen":
            eul = jax.vmap(lambda k: jax.random.uniform(k, (2,), minval=-1, maxval=1))(k1)
            goal = euler2quat(jnp.concatenate([eul, jnp.zeros((n, 1))], -1))
            anchor = goal
        elif self.task == "door":
            lo, hi = jnp.array([-0.3, 0.25, 0.252]), jnp.array([-0.2, 0.35, 0.35])
            anchor = jax.vmap(lambda k: jax.random.uniform(k, (3,), minval=lo, maxval=hi))(k1)
            goal = anchor
        elif self.task == "hammer":
            z = jax.vmap(lambda k: jax.random.uniform(k, (), minval=0.1, maxval=0.25))(k1)
            anchor = jnp.broadcast_to(self.fixture_pos, (n, 3)).at[:, 2].set(z)
            goal = anchor
        return goal, anchor

    def init_data(self, qpos, qvel, anchor=None):
        d = jax.vmap(self._make)(jnp.arange(qpos.shape[0]))
        d = d.replace(qpos=qpos.astype(jnp.float32), qvel=qvel.astype(jnp.float32))
        anchor = self._anchors(qpos.shape[0], anchor)
        if self.impl == "warp" and self.task in ["door", "hammer"]:
            # Warp skips world-welded geoms during forward kinematics; their
            # world transforms are cached by make_data. Move the cached fixture
            # geoms as well as body_pos, or collision geometry stays at the XML
            # location while sites and articulated children move to the reset pose.
            delta = anchor - self.fixture_pos
            d = d.replace(geom_xpos=d.geom_xpos.at[:, self.fixture_static_geoms].add(delta[:, None, :]))
        if self.impl == "warp" and self.task == "pen":
            # As with translated fixtures, Warp caches world-welded target
            # transforms. Update rotation as well as position for each goal.
            from mujoco.mjx._src import math as mjx_math
            rotation = jax.vmap(mjx_math.quat_to_mat)(anchor)
            positions = self.target_pos + jnp.einsum("bij,kj->bki", rotation, self.target_geom_pos, precision="highest")
            orientations = jnp.einsum("bij,kjl->bkil", rotation, self.target_geom_rot, precision="highest")
            d = d.replace(xquat=d.xquat.at[:, self.target_body].set(anchor),
                          xmat=d.xmat.at[:, self.target_body].set(rotation),
                          geom_xpos=d.geom_xpos.at[:, self.target_geoms].set(positions),
                          geom_xmat=d.geom_xmat.at[:, self.target_geoms].set(orientations))
        return self._fwd(d, anchor)

    def reset_qpos(self, anchor):
        qpos = jnp.tile(self.init_qpos, (anchor.shape[0], 1))
        return qpos.at[:, 30:33].add(anchor) if self.task == "relocate" else qpos

    def reset(self, key):
        keys = jax.random.split(key, self.N + 1)
        goal, anchor = self._sample(keys[1:])
        qpos = self.reset_qpos(anchor)
        d = self.init_data(qpos, jnp.zeros_like(qpos), anchor)
        std = self.std_obs(d, goal)
        st = EnvState(d, goal, anchor, jnp.zeros(self.N, jnp.int32), std, keys[1:])
        return st, self._out(self.features(std, None, d, anchor))

    def physics(self, d, a, anchor=None):
        d = d.replace(ctrl=self.act_mean + jnp.clip(a, -1, 1) * self.act_rng)
        anchor = self._anchors(a.shape[0], anchor)
        return jax.lax.fori_loop(0, 5, lambda i, d: self._step1(d, anchor), d)

    def step(self, st, a):
        """Returns new_state, (policy_obs, cond), reward, done, success, final_policy_obs (pre-reset)."""
        d = self.physics(st.data, a, st.anchor)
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
