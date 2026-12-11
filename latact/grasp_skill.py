"""The trained grasp RL policy (latact/grasp_rl.py) as a skill for the coding agent (latact/code_agent.py).

The LLM's script does the high-level arm motion in Cartesian space (palm_ik) and hands over to the grasp policy once the
palm is next to the object; the policy then outputs latent actions z that the frozen VAE decoder turns into joint
commands for the whole hand (arm + fingers), H env steps per z. Exposed to the generated code as GRASP and PREGRASP.

pregrasp_stats() summarizes the policy's training start states (perturbed human pre-grasp frames), i.e. the region
the LLM has to bring the hand into before calling GRASP.

Online learning (code_agent policy_api.grasp_online): with record=True the skill logs its own transitions
(obs, z, reward summed over the chunk, next obs, done) while it is in control, using the grasp-RL reward; OnlineSAC
(main process) fine-tunes the actor + critic on them between LLM iterations. A chunk is kept only if every one of its
actions was executed unchanged (the script may override / stop calling GRASP: those chunks are off-policy and dropped).
"""
import copy

import numpy as np
import torch

from latact.grasp_rl import Critic, LatentDecoder, PPOAgent, SACActor


def _rget(d, *keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


class GraspSkill:
    """GRASP.start() begins a grasp (its clock restarts at 0); GRASP.act() -> (n_act,) normalized action for the
    current env step: a new latent z every `chunk` calls, decoded into `chunk` actions."""

    def __init__(self, ckpt, u, n_act, device="cpu", record=False, stochastic=False, task=None):
        from latact.grasp_env import Task

        c = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = c["cfg"]
        self.u, self.n_act, self.device = u, n_act, device
        self.name = task or cfg.get("task", "relocate")
        self.task = Task(self.name, u)          # palm / object points, door angles, hand + object bodies
        self.record, self.stochastic = record, stochastic
        self.dec = LatentDecoder(cfg["decoder"], device, n_act)
        obs_dim = len(c["obs_rms"]["mean"])
        self.bound = cfg["decoder"].get("z_clip", 3.0)
        self.algo = c["algo"]
        if c["algo"] == "sac":
            self.actor = SACActor(obs_dim, c["z_dim"], cfg["sac"], self.bound)
        else:
            self.actor = PPOAgent(obs_dim, c["z_dim"], cfg["ppo"])
        self.actor.load_state_dict(c["actor"])
        self.actor.eval()
        self.mean, self.std = c["obs_rms"]["mean"], np.sqrt(c["obs_rms"]["var"] + 1e-8)
        ec, rc = cfg["env"], cfg["reward"]
        self.base, self.spc, self.cap = ec["episode_steps"], ec.get("steps_per_cm", 0), ec.get("max_episode_steps")
        # grasp-RL reward (old checkpoints use the ball-specific key names)
        self.rw = dict(d=_rget(rc, "palm_obj_dist", "palm_ball_dist"), c=rc["contacts"], cap=rc["contacts_cap"],
                       h=rc["height"], bonus=_rget(rc, "success_bonus", "lifted_bonus"), drop=rc["drop_penalty"],
                       lift=ec["lift_height"], ok_h=ec["lift_success_height"],
                       near=_rget(ec, "max_palm_obj_dist", "max_palm_ball_dist"), drop_z=_rget(ec, "drop_z", "ball_drop_z"),
                latch=rc.get("latch", 0.0), hinge=rc.get("hinge", 0.0), latch_open=ec.get("latch_open", 1.5),
                open=ec.get("open_success", 1.0))
        self.chunk = self.dec.chunk
        self.transitions = []
        self.reset_episode()

    def reset_episode(self):
        self.active, self.t, self.T, self.queue, self.z = False, 0, self.base, [], None
        self.pending, self.last_a, self.called = None, None, False

    def _palm_obj(self):
        return self.task.palm() - self.task.obj()

    def palm_obj_dist(self):
        return float(np.linalg.norm(self._palm_obj()))

    def contacts(self):
        """Number of distinct hand bodies touching the object (door: door + latch)."""
        m, dat, hb, ob = self.u.model, self.u.data, self.task.hand_bodies, self.task.obj_bodies
        bodies = set()
        for c in dat.contact[: dat.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in ob and b2 in hb:
                bodies.add(b2)
            elif b2 in ob and b1 in hb:
                bodies.add(b1)
        return len(bodies)

    def _obs(self):
        return np.concatenate([self.u._get_obs(), [min(self.t / self.T, 1.0)]]).astype(np.float32)

    def start(self, palm_obj_dist=None):
        """Begin the grasp now. Its time budget (the RL episode length it was trained with) grows with the current
        palm-object distance: T = base + steps_per_cm * cm, capped."""
        if palm_obj_dist is None:
            palm_obj_dist = self.palm_obj_dist()
        self.T = int(min(self.base + round(self.spc * 100 * palm_obj_dist), self.cap or 10 ** 9))
        self.active, self.t, self.queue = True, 0, []
        self.obj_z0 = float(self.task.obj()[2])
        self._close(None, False)
        return self

    @torch.no_grad()
    def act(self):
        if not self.active:
            self.start()
        if not self.queue:
            o = self._obs()
            x = torch.as_tensor(np.clip((o - self.mean) / self.std, -10, 10)[None], dtype=torch.float32)
            z = self.actor.act(x, deterministic=not self.stochastic).clamp(-self.bound, self.bound).cpu().numpy()
            self.z = z[0].copy()
            self.queue = list(self.dec(z, np.zeros((1, 0), np.float32))[0])
            if self.record:
                self._close(o, False)
                self.pending = dict(o=o, z=self.z, r=0.0, clean=True)
        self.t += 1
        self.last_a, self.called = np.asarray(self.queue.pop(0), float), True
        return self.last_a.copy()

    @property
    def done(self):
        """The grasp's training time budget has elapsed (the policy keeps acting; it just never trained past T)."""
        return self.active and self.t >= self.T

    # ------------------------------------------------------------------ online learning (called by the harness)
    def observe(self, a_exec, n_contacts=None):
        """After every env step while active: accumulate the grasp-RL reward into the current chunk; mark the chunk
        off-policy if this step's executed action is not GRASP's. Returns True if the object dropped (terminal)."""
        if not (self.record and self.active and self.pending is not None):
            self.called = False
            return False
        p, w = self.pending, self.rw
        if not self.called or self.last_a is None or not np.allclose(np.clip(a_exec, -1, 1), self.last_a, atol=1e-5):
            p["clean"] = False
        self.called = False
        d = self.palm_obj_dist()
        n_c = self.contacts()
        r = -w["d"] * d + w["c"] * min(n_c, w["cap"]) / w["cap"]
        if self.name == "door":   # same reward as latact/grasp_env.py
            latch, hinge = self.task.latch(), self.task.hinge()
            p["r"] += r + (w["latch"] * np.clip(latch / w["latch_open"], 0, 1) + w["hinge"] * np.clip(hinge / w["open"], 0, 1)
                           + w["bonus"] * (hinge > w["open"]))
            return False
        h = float(self.task.obj()[2]) - self.obj_z0
        near = d < w["near"]
        ok = h > w["ok_h"] and near
        p["r"] += r + w["h"] * np.clip(h, 0, w["lift"]) / w["lift"] * near + w["bonus"] * ok
        if self.task.obj()[2] < w["drop_z"]:
            p["r"] -= w["drop"]
            self._close(self._obs(), True)
            return True
        return False

    def _close(self, o_next, done):
        p, self.pending = self.pending, None
        if p is not None and p["clean"] and o_next is not None:
            self.transitions.append((p["o"], p["z"], np.float32(p["r"]), o_next, np.float32(done)))

    def end_episode(self):
        """Close the last chunk (truncated, bootstrapped) and hand over this episode's transitions."""
        if self.pending is not None:
            self._close(self._obs(), False)
        tr, self.transitions = self.transitions, []
        return tr


class OnlineSAC:
    """Continues SAC on transitions collected through GraspSkill(record=True). obs normalization stays frozen at the
    checkpoint's statistics (so the decoder / actor inputs keep their meaning)."""

    def __init__(self, ckpt, oc, device="cpu"):
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        if c["algo"] != "sac":
            raise ValueError("online grasp learning needs a SAC checkpoint (it continues the actor + critic)")
        self.c, self.oc = c, oc
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        sc = c["cfg"]["sac"]
        self.gamma, self.tau = sc["gamma"], sc["tau"]
        obs_dim, D = len(c["obs_rms"]["mean"]), c["z_dim"]
        bound = c["cfg"]["decoder"].get("z_clip", 3.0)
        self.actor = SACActor(obs_dim, D, sc, bound).to(self.device)
        self.actor.load_state_dict(c["actor"])
        self.critic = Critic(obs_dim, D, sc).to(self.device)
        self.critic.load_state_dict(c["critic"])
        self.target = copy.deepcopy(self.critic)
        self.log_alpha = torch.tensor(np.log(oc.get("alpha") or sc["init_alpha"]), device=self.device,
                                      requires_grad=True)
        self.target_ent = -float(D) * sc.get("target_entropy_scale", 1.0)
        lr = oc.get("lr", 1e-4)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.al_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.mean = c["obs_rms"]["mean"].astype(np.float32)
        self.std = np.sqrt(c["obs_rms"]["var"] + 1e-8).astype(np.float32)
        self.buf = {k: [] for k in ("o", "z", "r", "o2", "d")}
        self.n_updates = 0

    def add(self, transitions):
        for o, z, r, o2, d in transitions:
            for k, v in zip(("o", "z", "r", "o2", "d"), (o, z, r, o2, d)):
                self.buf[k].append(v)

    def __len__(self):
        return len(self.buf["r"])

    def _norm(self, x):
        return torch.as_tensor(np.clip((x - self.mean) / self.std, -10, 10), dtype=torch.float32, device=self.device)

    def update(self, n):
        if len(self) == 0 or n <= 0:
            return {}
        B = {k: np.asarray(v, np.float32) for k, v in self.buf.items()}
        bs, stats = min(self.oc.get("batch_size", 256), len(self)), []
        for _ in range(n):
            j = np.random.randint(0, len(self), bs)
            bo, bo2 = self._norm(B["o"][j]), self._norm(B["o2"][j])
            bz, br, bd = (torch.as_tensor(B[k][j], device=self.device) for k in ("z", "r", "d"))
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                z2, lp2 = self.actor(bo2)
                y = br + self.gamma * (1 - bd) * (torch.min(*self.target(bo2, z2)) - alpha * lp2)
            q1, q2 = self.critic(bo, bz)
            c_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            self.c_opt.zero_grad()
            c_loss.backward()
            self.c_opt.step()
            zn, lp = self.actor(bo)
            a_loss = (alpha * lp - torch.min(*self.critic(bo, zn))).mean()
            self.a_opt.zero_grad()
            a_loss.backward()
            self.a_opt.step()
            if self.oc.get("auto_alpha", False):
                al_loss = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
                self.al_opt.zero_grad()
                al_loss.backward()
                self.al_opt.step()
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
            stats.append((c_loss.item(), a_loss.item()))
        self.n_updates += n
        s = np.array(stats)
        return dict(updates=n, total_updates=self.n_updates, buffer=len(self), q_loss=float(s[:, 0].mean()),
                    pi_loss=float(s[:, 1].mean()), alpha=float(self.log_alpha.exp().item()))

    def save(self, path):
        c = dict(self.c, actor={k: v.cpu() for k, v in self.actor.state_dict().items()},
                 critic={k: v.cpu() for k, v in self.critic.state_dict().items()})
        torch.save(c, path)
        return path


def pregrasp_stats(grasp_cfg_path, task="relocate", n=400, seed=0):
    """Mean / std of the RL policy's training start states at level 1: hand joints and palm - object offset."""
    from latact.envs import make_env
    from latact.grasp_env import StartSampler, Task, load_cfg

    cfg = load_cfg(grasp_cfg_path, [f"task={task}"])
    env = make_env(task, "std", "none")
    env.reset(seed=0)
    t = Task(task, env.unwrapped)
    s = StartSampler(cfg["start"], t, cfg.get("cache_dir"))
    rng = np.random.default_rng(seed)
    Q, D = [], []
    for _ in range(n):
        s.sample(rng, np.array([0.0, 0.0, 0.25]), 1.0)
        Q.append(t.u.data.qpos[:t.nu].copy())
        D.append(t.palm() - t.obj())
    Q, D = np.array(Q), np.array(D)
    dist = np.linalg.norm(D, axis=1)
    env.close()
    return dict(q_mean=Q.mean(0).tolist(), q_std=Q.std(0).tolist(), palm_minus_obj_mean=D.mean(0).tolist(),
                palm_minus_obj_std=D.std(0).tolist(), dist_pcts=np.percentile(dist, [5, 25, 50, 75, 95]).tolist())
