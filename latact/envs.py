"""Adroit env construction + the four state variants used for policies / decoder conditioning.

State variants (all computed identically for live envs and for replayed demos):
  proprio     : hand joint angles + goal only (no object info)             -> "regular / realistic"
  std         : standard Adroit observation (hand joints + object/goal)    -> benchmark default
  priv_approx : std + finite-difference velocity of std ((o_t - o_{t-1})/dt)
  priv        : std + full MuJoCo state (qpos, qvel of hand AND object) + log1p(21 hand touch sensors)
Decoder-conditioning-only variants:
  hand        : hand joint angles only (the proposal's s_r)
  none        : empty (unconditioned decoder)
"""
import warnings

warnings.filterwarnings("ignore")
import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

TASKS = {"relocate": "AdroitHandRelocate-v1", "pen": "AdroitHandPen-v1", "door": "AdroitHandDoor-v1",
         "hammer": "AdroitHandHammer-v1"}
# DAPG success criterion: episode succeeds if goal achieved for more than N steps
SUCCESS_STEPS = {"relocate": 25, "pen": 20, "door": 25, "hammer": 25}
HAND_DIM = {"relocate": 30, "pen": 24, "hammer": 26}  # door: its obs has 27 of the 28 hand joints, so no "hand" variant
DT = 0.01
FEATURE_MODES = ["none", "hand", "proprio", "std", "priv_approx", "priv"]


def hand_from_std(task, o):
    if task not in HAND_DIM:
        raise ValueError(f"'hand' features are not defined for {task}")
    return o[..., : HAND_DIM[task]]


def proprio_from_std(task, o):
    if task == "relocate":  # hand qpos + (palm - target): palm is FK of hand qpos, target is the goal
        return np.concatenate([o[..., :30], o[..., 33:36]], -1)
    if task == "pen":  # hand qpos + desired pen orientation
        return np.concatenate([o[..., :24], o[..., 36:39]], -1)
    raise ValueError(task)


def touch_adr(model):
    import mujoco
    return np.array([model.sensor_adr[i] for i in range(model.nsensor) if model.sensor_type[i] == mujoco.mjtSensor.mjSENS_TOUCH])


class _TouchReader:
    def __init__(self, u):
        self.u, self.adr = u, touch_adr(u.model)

    def __call__(self):
        return np.log1p(np.maximum(self.u.data.sensordata[self.adr], 0.0))


def relocate_reward(o, u):
    """DAPG relocate dense reward. gymnasium-robotics 1.4.2 AdroitHandRelocate-v1 has a sign bug
    (+0.1*||palm-obj|| instead of -0.1*||palm-obj||), so we recompute it here."""
    obj = u.data.xpos[u.obj_body_id]
    palm = u.data.site_xpos[u.S_grasp_site_id]
    tgt = u.data.site_xpos[u.target_obj_site_id]
    r = -0.1 * np.linalg.norm(palm - obj)
    if obj[2] > 0.04:
        r += 1.0 - 0.5 * np.linalg.norm(palm - tgt) - 0.5 * np.linalg.norm(obj - tgt)
    dist = np.linalg.norm(obj - tgt)
    return r + 10.0 * (dist < 0.1) + 20.0 * (dist < 0.05)


def door_reward(u, goal_distance):
    """DAPG door dense reward; gymnasium-robotics 1.4.2 has +0.1*||palm-handle|| instead of -0.1 (as for relocate)."""
    handle = u.data.site_xpos[u.handle_site_id]
    palm = u.data.site_xpos[u.grasp_site_id]
    r = -0.1 * np.linalg.norm(palm - handle) - 0.1 * (goal_distance - 1.57) ** 2 - 1e-5 * np.sum(u.data.qvel ** 2)
    return r + 2.0 * (goal_distance > 0.2) + 8.0 * (goal_distance > 1.0) + 10.0 * (goal_distance > 1.35)


def hammer_reward(u):
    """DAPG hammer dense reward; gymnasium-robotics 1.4.2 has +0.1*||palm-hammer|| instead of -0.1."""
    hamm = u.data.xpos[u.obj_body_id]
    palm = u.data.site_xpos[u.S_grasp_site_id]
    head = u.data.site_xpos[u.tool_site_id]
    nail = u.data.site_xpos[u.target_obj_site_id]
    goal = u.data.site_xpos[u.goal_site_id]
    d = np.linalg.norm(nail - goal)
    r = -0.1 * np.linalg.norm(palm - hamm) - np.linalg.norm(head - nail) - 10 * d - 1e-2 * np.linalg.norm(u.data.qvel)
    return r + 2.0 * (hamm[2] > 0.04 and head[2] > 0.04) + 25.0 * (d < 0.020) + 75.0 * (d < 0.010)


def compute_features(task, u, contact_reader, std_obs, prev_std_obs):
    """All feature variants from the current sim state. prev_std_obs=None at episode start.
    door/hammer: no 'proprio' variant, hammer only has 'hand' (door's obs lacks one hand joint)."""
    vel = np.zeros_like(std_obs) if prev_std_obs is None else (std_obs - prev_std_obs) / DT
    f = {
        "none": np.zeros(0, np.float32),
        "std": std_obs,
        "priv_approx": np.concatenate([std_obs, vel]),
        "priv": np.concatenate([std_obs, u.data.qpos, u.data.qvel, contact_reader()]).astype(np.float32),
    }
    if task in HAND_DIM:
        f["hand"] = hand_from_std(task, std_obs)
    if task in ("relocate", "pen"):
        f["proprio"] = proprio_from_std(task, std_obs)
    return f


class AdroitFeatures(gym.Wrapper):
    """Returns Dict obs {"policy": feats[obs_mode], "cond": feats[cond_mode]} and per-step info['success']."""

    def __init__(self, env, task, obs_mode="std", cond_mode="none"):
        super().__init__(env)
        self.task, self.obs_mode, self.cond_mode = task, obs_mode, cond_mode
        self.u = env.unwrapped
        self.contacts = _TouchReader(self.u)
        self.prev = None
        f = self._feats(np.zeros(env.observation_space.shape, np.float32))
        box = lambda n: gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.observation_space = gym.spaces.Dict(
            {"policy": box(len(f[obs_mode])), "cond": box(len(f[cond_mode]))}
        )

    def _feats(self, o):
        f = compute_features(self.task, self.u, self.contacts, o, self.prev)
        return {k: v.astype(np.float32) for k, v in f.items()}

    def _out(self, o):
        f = self._feats(o)
        self.prev = o.copy()
        return {"policy": f[self.obs_mode], "cond": f[self.cond_mode]}

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.prev = None
        return self._out(o), info

    def step(self, a):
        o, r, term, trunc, info = self.env.step(np.clip(a, -1.0, 1.0))
        info["success"] = float(info.get("success", 0.0))
        if self.task == "relocate":
            r = relocate_reward(o, self.u)
        elif self.task == "door":
            r = door_reward(self.u, float(self.u.data.qpos[self.u.door_hinge_addrs]))
        elif self.task == "hammer":
            r = hammer_reward(self.u)
        return self._out(o), r, term, trunc, info


def make_env(task, obs_mode="std", cond_mode="none", render=False, **kw):
    env = gym.make(TASKS[task], render_mode="rgb_array" if render else None, **kw)
    return AdroitFeatures(env, task, obs_mode, cond_mode)

