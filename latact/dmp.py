"""Discrete Dynamic Movement Primitives (Ijspeert et al. 2013), vectorized over joints, plus primitives fit from the
relocate human demos. Used as an optional helper library by the code-as-policy agent (latact/code_agent.py).

  tau * dv = alpha * (beta * (g - y) - v) + f(x),   tau * dy = v,   tau * dx = -alpha_x * x
  f(x) = x * sum_i psi_i(x) w_i / sum_i psi_i(x)      (optionally scaled by (g - y0) / (g_demo - y0_demo))

With w = 0 a DMP is a smooth, critically damped point-to-point move from y0 to g that takes about T steps.
"""
import numpy as np

DT = 0.01


class DMP:
    def __init__(self, n_dims, n_basis=20, alpha=25.0, alpha_x=4.0, scale=False):
        self.n, self.nb, self.alpha, self.beta, self.alpha_x, self.scale = n_dims, n_basis, alpha, alpha / 4, alpha_x, scale
        self.c = np.exp(-alpha_x * np.linspace(0, 1, n_basis))               # basis centres in phase x
        d = np.diff(self.c)
        self.h = 1.0 / np.append(d, d[-1]) ** 2                               # basis widths
        self.w = np.zeros((n_dims, n_basis))
        self.y0_demo = self.g_demo = None
        self.T_demo = 100
        self.y = self.v = self.g = self.y0 = None
        self.x, self.tau, self.dt = 1.0, 1.0, DT

    # ------------------------------------------------------------------------------------------- learning
    def _psi(self, x):
        return np.exp(-self.h * (np.asarray(x)[..., None] - self.c) ** 2)    # (..., n_basis)

    def fit(self, Y, dt=DT):
        """Fit the forcing term to a demo trajectory Y (T, n_dims). Returns self."""
        Y = np.asarray(Y, float)
        T = len(Y)
        tau = (T - 1) * dt
        yd = np.gradient(Y, dt, axis=0)
        ydd = np.gradient(yd, dt, axis=0)
        x = np.exp(-self.alpha_x * np.arange(T) * dt / tau)
        y0, g = Y[0], Y[-1]
        f = tau ** 2 * ydd - self.alpha * (self.beta * (g - Y) - tau * yd)  # (T, n)
        if self.scale:
            f = f / np.where(np.abs(g - y0) > 1e-3, g - y0, 1.0)
        psi = self._psi(x)                                                    # (T, nb)
        s = x[:, None] * psi                                                  # (T, nb)
        self.w = ((s[:, :, None] * f[:, None, :]).sum(0) / ((x[:, None] ** 2 * psi).sum(0)[:, None] + 1e-10)).T
        self.y0_demo, self.g_demo, self.T_demo = y0, g, T
        return self

    @classmethod
    def average(cls, dmps):
        """Mean of several fitted DMPs (weights, start / goal poses and durations)."""
        d0 = dmps[0]
        out = cls(d0.n, d0.nb, d0.alpha, d0.alpha_x, d0.scale)
        out.w = np.mean([d.w for d in dmps], 0)
        out.y0_demo = np.mean([d.y0_demo for d in dmps], 0)
        out.g_demo = np.mean([d.g_demo for d in dmps], 0)
        out.T_demo = int(round(np.mean([d.T_demo for d in dmps])))
        return out

    # ------------------------------------------------------------------------------------------- execution
    def reset(self, y0, goal=None, T=None, dt=DT):
        """Start a new movement from y0 (n_dims,) toward goal (default: the demo goal) lasting about T steps
        (default: the demo duration)."""
        self.y0 = np.array(y0, float).reshape(self.n)
        self.g = np.array(self.g_demo if goal is None else goal, float).reshape(self.n)
        self.y, self.v, self.x, self.dt = self.y0.copy(), np.zeros(self.n), 1.0, dt
        self.tau = max((T or self.T_demo) - 1, 1) * dt
        return self

    def step(self, goal=None, substeps=4):
        """Advance one control step (optionally moving the goal) and return the next target y (n_dims,)."""
        if goal is not None:
            self.g = np.array(goal, float).reshape(self.n)
        h = self.dt / substeps
        for _ in range(substeps):
            psi = self._psi(self.x)
            f = self.x * (self.w @ psi) / (psi.sum() + 1e-10)
            if self.scale and self.g_demo is not None:
                f = f * np.where(np.abs(self.g_demo - self.y0_demo) > 1e-3, self.g - self.y0, 1.0)
            dv = (self.alpha * (self.beta * (self.g - self.y) - self.v) + f) / self.tau
            self.y = self.y + h * self.v / self.tau
            self.v = self.v + h * dv
            self.x = self.x + h * (-self.alpha_x * self.x / self.tau)
        return self.y.copy()

    @property
    def done(self):
        """True once the phase has run its nominal duration (the system keeps converging to the goal after that)."""
        return self.x < np.exp(-self.alpha_x)

    def rollout(self, y0, goal=None, T=None, dt=DT):
        """Open-loop plan: (T, n_dims) targets from y0 toward goal."""
        self.reset(y0, goal, T, dt)
        return np.stack([self.step() for _ in range(T or self.T_demo)])

    # ------------------------------------------------------------------------------------------- (de)serialize
    def state_dict(self):
        return dict(n=self.n, nb=self.nb, alpha=self.alpha, alpha_x=self.alpha_x, scale=self.scale, w=self.w,
                    y0_demo=self.y0_demo, g_demo=self.g_demo, T_demo=self.T_demo)

    @classmethod
    def from_state(cls, s):
        d = cls(s["n"], s["nb"], s["alpha"], s["alpha_x"], s["scale"])
        d.w, d.y0_demo, d.g_demo, d.T_demo = np.asarray(s["w"]), s["y0_demo"], s["g_demo"], s["T_demo"]
        return d


# ---------------------------------------------------------------------------------------- demo primitives
def fit_relocate_prims(demo_npz, cache_dir=None, episodes=None, grasp_window=60, n_basis=20):
    """Fit primitives on the relocate human demos. For every demo episode, find the lift onset (ball 1 cm above its
    start height) and the moment the ball is closest to the target, then fit
      grasp : wrist + finger + thumb position TARGETS (actuators 6:30, the demo actions) over [lift - grasp_window, lift]
              (targets, not joint angles: while the fingers press on the ball the targets are more closed than the joints)
      carry : the 6 arm joints (joint angles) from the lift onset to the closest approach to the target
    and average them over the episodes. Returns ({name: DMP state_dict}, meta) where meta has demo statistics
    (pre-grasp palm offset from the ball, arm pose at grasp, ...)."""
    from latact.envs import make_env
    from latact.llm_agent import demo_states, resolve

    d = np.load(resolve(demo_npz, cache_dir))
    env = make_env("relocate")
    env.reset(seed=0)
    u = env.unwrapped
    grasp, carry, meta = [], [], dict(pregrasp_palm_minus_ball=[], pregrasp_arm=[], pregrasp_fingers=[],
                                      grasp_palm_minus_ball=[], grasp_arm=[], carry_steps=[])
    for k in (episodes if episodes is not None else np.unique(d["episode"])):
        idx = np.where(d["episode"] == k)[0]
        balls, palms, tgts, qs = [], [], [], []
        for _ in demo_states("relocate", d, idx, u):
            balls.append(u.data.xpos[u.obj_body_id].copy())
            palms.append(u.data.site_xpos[u.S_grasp_site_id].copy())
            tgts.append(u.data.site_xpos[u.target_obj_site_id].copy())
            qs.append(u.data.qpos[:30].copy())
        balls, palms, tgts, qs = map(np.array, (balls, palms, tgts, qs))
        lift = int(np.argmax(balls[:, 2] > balls[0, 2] + 0.01))
        if lift < grasp_window + 1:
            continue
        reach = lift + 1 + int(np.argmin(np.linalg.norm(balls[lift + 1:] - tgts[lift + 1:], axis=1)))
        targets = u.act_mean + d["actions"][idx] * u.act_rng       # actuator targets (= joint targets for 6:30)
        g0 = lift - grasp_window
        grasp.append(DMP(24, n_basis).fit(targets[g0:lift + 1, 6:30]))
        if reach - lift >= 10:
            carry.append(DMP(6, n_basis).fit(qs[lift:reach + 1, :6]))
            meta["carry_steps"].append(reach - lift)
        meta["pregrasp_palm_minus_ball"].append(palms[g0] - balls[g0])
        meta["pregrasp_arm"].append(qs[g0, :6])
        meta["pregrasp_fingers"].append(qs[g0, 6:30])
        meta["grasp_palm_minus_ball"].append(palms[lift] - balls[lift])
        meta["grasp_arm"].append(qs[lift, :6])
    env.close()
    meta = {k: np.mean(v, 0) for k, v in meta.items()}
    meta["n_demos"] = len(grasp)
    return {"grasp": DMP.average(grasp).state_dict(), "carry": DMP.average(carry).state_dict()}, meta


def fit_hammer_prims(demo_npz, cache_dir=None, episodes=None, grasp_window=40, n_basis=20):
    """Fit primitives on the hammer human demos (Minari-converted: standard observations + actions, no sim state).
    Standard obs layout: 0:26 hand joints, 26 nail depth, 27:33 hammer velocity, 33:36 palm, 36:39 hammer (handle
    centre), 39:42 hammer euler, 42:45 nail head, 45 nail impact. Per episode: lift = the hammer 2 cm above its start,
    impact = the first nail-impact reading after the lift; then fit
      reach : arm + wrist joints (0:4) from the first arm motion to the grasp start (lift - grasp_window)
      grasp : finger + thumb position TARGETS (actuators 4:26, the demo actions) over [lift - grasp_window, lift]
      swing : arm + wrist joints (0:4) from the lift to 5 steps after the first impact
    and average them. Returns ({name: DMP state_dict}, meta) with demo statistics and a per-demo table."""
    from latact.envs import make_env
    from latact.llm_agent import resolve

    d = np.load(resolve(demo_npz, cache_dir))
    env = make_env("hammer")
    u = env.unwrapped
    mean, rng = u.act_mean.copy(), u.act_rng.copy()
    env.close()
    P = {"reach": [], "grasp": [], "swing": []}
    meta = dict(pregrasp_q=[], pregrasp_palm_minus_hammer=[], grasp_q=[], impact_q=[], impact_palm=[], lift_t=[],
                impact_t=[], swing_steps=[])
    table = []
    for k in (episodes if episodes is not None else np.unique(d["episode"])):
        idx = np.where(d["episode"] == k)[0]
        O, A = d["feat_std"][idx].astype(float), d["actions"][idx].astype(float)
        hz = O[:, 38]
        lift = int(np.argmax(hz > hz[0] + 0.02))
        hits = np.where(O[lift:, 45] > 0)[0]
        if lift < grasp_window + 10 or not len(hits):
            continue
        imp = lift + int(hits[0])
        g0 = lift - grasp_window
        move = int(np.argmax(np.abs(O[:, :4]).max(1) > 0.02))
        if g0 - move >= 10:
            P["reach"].append(DMP(4, n_basis).fit(O[move:g0 + 1, :4]))
        P["grasp"].append(DMP(22, n_basis).fit((mean + A * rng)[g0:lift + 1, 4:26]))
        end = min(imp + 5, len(O) - 1)
        if end - lift >= 10:
            P["swing"].append(DMP(4, n_basis).fit(O[lift:end + 1, :4]))
            meta["swing_steps"].append(end - lift)
        meta["pregrasp_q"].append(O[g0, :4])
        meta["pregrasp_palm_minus_hammer"].append(O[g0, 33:36] - O[g0, 36:39])
        meta["grasp_q"].append(O[lift, :4])
        meta["impact_q"].append(O[imp, :4])
        meta["impact_palm"].append(O[imp, 33:36])
        meta["lift_t"].append(lift)
        meta["impact_t"].append(imp)
        table.append(dict(episode=int(k), nail_z=float(O[0, 44]), lift_t=lift, impact_t=imp, impact_q=O[imp, :4].tolist(),
                          max_depth=float(O[:, 26].max()), steps_driven=int((O[:, 26] > 0.081).sum())))
    meta = {k: np.mean(v, 0) for k, v in meta.items()}
    meta["n_demos"] = len(table)
    meta["grasp_window"] = grasp_window
    meta["table"] = table
    return {k: DMP.average(v).state_dict() for k, v in P.items() if v}, meta
