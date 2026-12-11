"""PPO / SAC grasp policies acting through the frozen latent action decoder, from perturbed pre-grasp starts.

  z ~ pi(. | obs),  actions = clip(decode(z, cond), -1, 1)   (one z -> `chunk` env steps, all 30 actuators)

The start states (latact/grasp_env.py) put the hand near the ball, standing in for a high-level controller (the LLM
agent) that has already brought the arm there; the policy learns the final approach, the grasp and the lift.

  python -m latact.grasp_env --config latact/configs/grasp_rl.yaml --viz runs_grasp/starts.png   # look at the starts
  python -m latact.grasp_rl  --config latact/configs/grasp_rl.yaml --set algo=sac
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch
import torch.nn as nn
import yaml

from latact.grasp_env import ACT_DIM, VIEW, GraspEnv, close_camera, load_cfg

# ------------------------------------------------------------------------------------------------ vector env


def _worker(remote, cfg, seed, frames, cond_mode):
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)
    env = GraspEnv(cfg, seed=seed, frames=frames, cond_mode=cond_mode)
    while True:
        cmd, data = remote.recv()
        if cmd == "level":
            env.set_level(data)
            remote.send(None)
        elif cmd == "reset":
            (o, c), _ = env.reset(seed=data)
            remote.send((o, c))
        elif cmd == "step":
            o, c, r, te, tr, info = env.step(data)
            final = None
            if te or tr:
                final = o
                (o, c), _ = env.reset()
            remote.send((o, c, r, te, tr, info, final))
        elif cmd == "close":
            remote.close()
            return


class VecEnv:
    """Subprocess envs with same-step auto-reset; step returns the true final obs of finished episodes."""

    def __init__(self, cfg, n, seed, frames, cond_mode):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cfg, seed + i, frames, cond_mode), daemon=True)
            p.start()
            self.remotes.append(a)
            self.procs.append(p)
        self.n, self.seed = n, seed

    def set_level(self, level):
        for r in self.remotes:
            r.send(("level", float(level)))
        for r in self.remotes:
            r.recv()

    def reset(self, seeds=None):
        seeds = seeds if seeds is not None else [self.seed * 1000 + i for i in range(self.n)]
        for r, s in zip(self.remotes, seeds):
            r.send(("reset", int(s)))
        o, c = zip(*[r.recv() for r in self.remotes])
        return np.stack(o), np.stack(c)

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        out = [r.recv() for r in self.remotes]
        o, c, rew, te, tr, info, final = zip(*out)
        return (np.stack(o), np.stack(c), np.array(rew, np.float32), np.array(te), np.array(tr), list(info),
                {i: f for i, f in enumerate(final) if f is not None})

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


# ------------------------------------------------------------------------------------------------ helpers
class RunningMeanStd:
    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state(self):
        return dict(mean=self.mean, var=self.var, count=self.count)


def mlp(i, o, hidden, layers, act=nn.Tanh, ln=False, out_std=None):
    mods, d = [], i
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        if out_std is not None:
            nn.init.orthogonal_(lin.weight, np.sqrt(2))
            nn.init.zeros_(lin.bias)
        mods += [lin] + ([nn.LayerNorm(hidden)] if ln else []) + [act()]
        d = hidden
    last = nn.Linear(d, o)
    if out_std is not None:
        nn.init.orthogonal_(last.weight, out_std)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


class LatentDecoder:
    """Batched frozen decoder: z (N, dim), cond (N, cond_dim) -> actions (N, chunk, act_dim) in [-1, 1]."""

    def __init__(self, dc, device, act_dim=30):
        from latact.action_reps import RepeatRep, load_rep
        from latact.llm_agent import resolve

        rep = load_rep(resolve(dc["checkpoint"], dc.get("cache_dir")), act_dim)
        self.rep = (RepeatRep(rep, dc["repeat"]) if dc.get("repeat", 1) > 1 else rep).to(device)
        for p in self.rep.parameters():
            p.requires_grad_(False)
        self.dim, self.cond_mode, self.chunk = self.rep.dim, self.rep.cond_mode, getattr(self.rep, "chunk", 1)
        self.kind = getattr(rep, "kind", "?")
        self.device = device

    @torch.no_grad()
    def __call__(self, z, cond):
        a = self.rep.decode(torch.as_tensor(z, dtype=torch.float32, device=self.device),
                            torch.as_tensor(cond, dtype=torch.float32, device=self.device))
        return a.clamp(-1, 1).cpu().numpy().reshape(len(z), self.chunk, -1)


# ------------------------------------------------------------------------------------------------ policies
class PPOAgent(nn.Module):
    def __init__(self, obs_dim, z_dim, pc):
        super().__init__()
        h, l = pc["hidden"], pc["layers"]
        self.critic = mlp(obs_dim, 1, h, l, out_std=1.0)
        self.actor = mlp(obs_dim, z_dim, h, l, out_std=0.01)
        self.logstd = nn.Parameter(torch.full((z_dim,), float(pc["init_logstd"])))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.logstd.exp().expand(x.shape[0], -1))

    def act(self, x, deterministic=True):
        return self.actor(x) if deterministic else self.dist(x).sample()


class SACActor(nn.Module):
    """Tanh-squashed Gaussian, scaled to [-bound, bound] (bound = z_clip for latents, 1 for full actions)."""

    def __init__(self, obs_dim, z_dim, sc, bound):
        super().__init__()
        self.net = mlp(obs_dim, 2 * z_dim, sc["hidden"], sc["layers"], act=nn.ReLU, ln=True)
        self.bound = bound

    def forward(self, x):
        mu, logstd = self.net(x).chunk(2, -1)
        logstd = logstd.clamp(-5, 2)
        u = mu + torch.randn_like(mu) * logstd.exp()
        y = torch.tanh(u)
        lp = (torch.distributions.Normal(mu, logstd.exp()).log_prob(u) - torch.log(self.bound * (1 - y ** 2) + 1e-6)).sum(-1)
        return y * self.bound, lp

    def act(self, x, deterministic=True):
        if deterministic:
            return torch.tanh(self.net(x).chunk(2, -1)[0]) * self.bound
        return self(x)[0]


class Critic(nn.Module):
    def __init__(self, obs_dim, z_dim, sc):
        super().__init__()
        self.q1 = mlp(obs_dim + z_dim, 1, sc["hidden"], sc["layers"], act=nn.ReLU, ln=True)
        self.q2 = mlp(obs_dim + z_dim, 1, sc["hidden"], sc["layers"], act=nn.ReLU, ln=True)

    def forward(self, x, z):
        xz = torch.cat([x, z], -1)
        return self.q1(xz).squeeze(-1), self.q2(xz).squeeze(-1)


# ------------------------------------------------------------------------------------------------ eval / video
@torch.no_grad()
def evaluate(actor, dec, obs_rms, venv, n_eps, z_bound, device, seed=10 ** 6):
    """Deterministic policy on fixed start seeds (the same starts at every evaluation)."""
    res = []
    for k in range(0, n_eps, venv.n):
        m = min(venv.n, n_eps - k)
        o, c = venv.reset([seed + k + i for i in range(venv.n)])
        ret, done = np.zeros(venv.n), np.zeros(venv.n, bool)
        info_end = [None] * venv.n
        while not done[:m].all():
            z = actor.act(torch.as_tensor(obs_rms.norm(o), device=device)).clamp(-z_bound, z_bound).cpu().numpy()
            o, c, r, te, tr, info, _ = venv.step(dec(z, c))
            for i in range(m):
                if not done[i]:
                    ret[i] += r[i]
                    if te[i] or tr[i]:
                        done[i], info_end[i] = True, info[i]
        res += [(ret[i], info_end[i]) for i in range(m)]
    R = np.array([r for r, _ in res])
    return dict(eval_return=R.mean(), eval_success=np.mean([i["success"] for _, i in res]),
                eval_ok_steps=np.mean([i["ok_steps"] for _, i in res]),
                eval_final_height=np.mean([i["obj_height"] for _, i in res]),
                eval_final_hinge=np.mean([i.get("hinge", 0.0) for _, i in res]),
                eval_final_contacts=np.mean([i["contacts"] for _, i in res]),
                eval_start_dist=np.mean([i["start_dist"] for _, i in res]))


@torch.no_grad()
def record_video(cfg, actor, dec, obs_rms, frames, z_bound, device, path, n=4, seed=10 ** 6, size=320):
    import imageio.v2 as imageio
    import mujoco

    env = GraspEnv(cfg, seed=seed, frames=frames, cond_mode=dec.cond_mode)
    rend = mujoco.Renderer(env.u.model, size, size)
    video, ok = [], []
    for k in range(n):
        (o, c), _ = env.reset(seed=seed + k)
        done, info = False, {}
        while not done:
            z = actor.act(torch.as_tensor(obs_rms.norm(o[None]), device=device)).clamp(-z_bound, z_bound).cpu().numpy()
            for a in dec(z, c[None])[0]:
                o, c, r, te, tr, info = env.step(a[None])
                d, az, el = VIEW[env.name]["close"]
                rend.update_scene(env.u.data, camera=close_camera(env, d + 0.25, az, el))
                video.append(rend.render().copy())
                done = te or tr
                if done:
                    break
        ok.append(info["success"])
    imageio.mimsave(path, video, fps=cfg["logging"].get("video_fps", 50))
    return ok


# ------------------------------------------------------------------------------------------------ curriculum
class Curriculum:
    """Difficulty level in [0, 1]: starts at `start_level`; once the training success rate over the last `window`
    episodes started at the current level reaches `promote_at`, the level goes up by `step` (and down by `step` if it
    falls below `demote_below`). The level scales the start perturbations and how far before the demo's lift the
    start frame may be (latact/grasp_env.py); episode time grows with the start distance (env.steps_per_cm)."""

    def __init__(self, cc, venv):
        self.cc, self.venv = cc, venv
        self.enabled = bool(cc.get("enabled"))
        self.level = cc["start_level"] if self.enabled else 1.0
        self.hist = []
        venv.set_level(self.level)

    def update(self, infos_done):
        """infos_done: list of (success, start level) of finished training episodes."""
        if not self.enabled:
            return
        self.hist += [s for s, lv in infos_done if abs(lv - self.level) < 1e-9]
        cc = self.cc
        if len(self.hist) < cc["window"]:
            return
        rate = np.mean(self.hist[-cc["window"]:])
        new = self.level
        if rate >= cc["promote_at"] and self.level < 1.0:
            new = min(1.0, self.level + cc["step"])
        elif cc.get("demote_below") is not None and rate < cc["demote_below"] and self.level > cc["start_level"]:
            new = max(cc["start_level"], self.level - cc["step"])
        if new != self.level:
            print(f"curriculum: success {rate:.2f} over {cc['window']} eps -> level {self.level:.2f} -> {new:.2f}", flush=True)
            self.level = new
            self.hist = []
            self.venv.set_level(new)


# ------------------------------------------------------------------------------------------------ training
class Logger:
    """train.csv + stdout, and Weights & Biases when logging.wandb.enabled (x-axis: env_steps)."""

    def __init__(self, out, cfg):
        self.f, self.w, self.out = open(os.path.join(out, "train.csv"), "w", newline=""), None, out
        self.keys = None
        self.wandb = None
        wc = cfg["logging"].get("wandb") or {}
        if wc.get("enabled"):
            import wandb

            self.wandb = wandb.init(project=wc.get("project"), entity=wc.get("entity"), group=wc.get("group"),
                                    name=wc.get("name") or os.path.basename(out.rstrip("/")), tags=wc.get("tags"),
                                    dir=out, config=cfg, mode=wc.get("mode", "online"))
            self.wandb.define_metric("env_steps")
            self.wandb.define_metric("*", step_metric="env_steps")

    def video(self, path, key="video"):
        if self.wandb is not None:
            import wandb

            self.wandb.log({key: wandb.Video(path, format="mp4")})

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()

    def __call__(self, row):
        if self.w is None:
            self.keys = list(row) + [k for k in ["train_return", "train_success", "eval_return", "eval_success",
                                                  "eval_ok_steps", "eval_final_height", "eval_final_hinge", "eval_final_contacts",
                                                  "train_ep_len", "eval_start_dist"]
                                     if k not in row]
            self.w = csv.DictWriter(self.f, fieldnames=self.keys, extrasaction="ignore")
            self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()
        if self.wandb is not None:
            self.wandb.log({k: float(v) for k, v in row.items()})
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, (float, np.floating)) else f"{k}={v}" for k, v in row.items()),
              flush=True)


def save_ckpt(path, cfg, algo, nets, obs_rms, dec):
    torch.save(dict(algo=algo, cfg=cfg, obs_rms=obs_rms.state(), z_dim=dec.dim, chunk=dec.chunk,
                    **{k: v.state_dict() for k, v in nets.items()}), path)


class Trainer:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        tc, cc = cfg["train"], cfg["curriculum"]
        # A training ablation can retain the baseline's held-out start sampling.
        self.eval_cfg = {**cfg, "curriculum": {**cc, "enabled": cc.get("eval_enabled", cc.get("enabled", False))}}
        self.device = torch.device(tc["device"] if torch.cuda.is_available() or tc["device"] == "cpu" else "cpu")
        self.dec = LatentDecoder(cfg["decoder"], self.device, ACT_DIM[cfg.get("task", "relocate")])
        self.z_bound = 1.0 if self.dec.kind == "full" else cfg["decoder"]["z_clip"]
        tmp = GraspEnv(cfg, seed=0, cond_mode=self.dec.cond_mode)       # demo frames computed once, shared
        self.frames = tmp.sampler.frames
        del tmp
        self.venv = VecEnv(cfg, tc["num_envs"], tc["seed"], self.frames, self.dec.cond_mode)
        self.eval_venv = VecEnv(self.eval_cfg, min(tc["eval_episodes"], tc["num_envs"]), tc["seed"] + 5000, self.frames,
                                self.dec.cond_mode)
        self.eval_venv.set_level(cc.get("eval_level", 1.0))
        self.curr = Curriculum(cc, self.venv)
        self.obs_dim = self.venv.reset()[0].shape[1]
        self.obs_rms = RunningMeanStd(self.obs_dim)
        self.log = Logger(out, cfg)
        self.best = -np.inf
        self.t0 = time.time()
        print(f"decoder={self.dec.kind}/{self.dec.cond_mode} z_dim={self.dec.dim} chunk={self.dec.chunk} "
              f"obs_dim={self.obs_dim} device={self.device} z_bound={self.z_bound}", flush=True)

    def maybe_eval(self, row, actor, nets, final=False):
        tc = self.cfg["train"]
        row["level"] = self.curr.level
        if not (final or row["env_steps"] >= self.next_eval):
            return
        self.next_eval += tc["eval_every"]
        row.update(evaluate(actor, self.dec, self.obs_rms, self.eval_venv, tc["eval_episodes"], self.z_bound, self.device))
        save_ckpt(os.path.join(self.out, "last.pt"), self.cfg, self.cfg["algo"], nets, self.obs_rms, self.dec)
        score = row["eval_success"] + 1e-4 * row["eval_return"]
        if score > self.best:
            self.best = score
            save_ckpt(os.path.join(self.out, "best.pt"), self.cfg, self.cfg["algo"], nets, self.obs_rms, self.dec)
        if final and self.cfg["logging"]["video"]:
            ok = record_video(self.eval_cfg, actor, self.dec, self.obs_rms, self.frames, self.z_bound, self.device,
                              os.path.join(self.out, "final.mp4"), self.cfg["logging"]["video_episodes"])
            print(f"video: final.mp4, success {ok}", flush=True)
            self.log.video(os.path.join(self.out, "final.mp4"), "final_video")

    # ------------------------------------------------------------------ PPO
    def ppo(self):
        pc, tc = self.cfg["ppo"], self.cfg["train"]
        dev, N, T, D = self.device, tc["num_envs"], pc["rollout_steps"], self.dec.dim
        agent = PPOAgent(self.obs_dim, D, pc).to(dev)
        opt = torch.optim.Adam(agent.parameters(), lr=pc["lr"], eps=1e-5)
        ret_rms, disc = RunningMeanStd(()), np.zeros(N)
        o, c = self.venv.reset()
        steps, self.next_eval = 0, 0
        n_updates = max(1, tc["total_env_steps"] // (N * T * self.dec.chunk))
        ep_ret, done_eps = np.zeros(N), []
        for upd in range(n_updates):
            for g in opt.param_groups:
                g["lr"] = pc["lr"] * (1 - upd / n_updates)
            B = dict(obs=np.zeros((T, N, self.obs_dim), np.float32), z=np.zeros((T, N, D), np.float32),
                     lp=np.zeros((T, N), np.float32), v=np.zeros((T, N), np.float32), r=np.zeros((T, N), np.float32),
                     d=np.zeros((T, N), np.float32))
            for t in range(T):
                self.obs_rms.update(o)
                x = torch.as_tensor(self.obs_rms.norm(o), device=dev)
                with torch.no_grad():
                    dist = agent.dist(x)
                    z = dist.sample()
                    lp, v = dist.log_prob(z).sum(-1), agent.value(x)
                zc = z.clamp(-self.z_bound, self.z_bound).cpu().numpy()
                o, c, r, te, tr, info, final = self.venv.step(self.dec(zc, c))
                steps += N * self.dec.chunk
                ep_ret += r
                disc = disc * pc["gamma"] + r
                ret_rms.update(disc)
                rn = r / np.sqrt(ret_rms.var + 1e-8)
                for i, fo in final.items():
                    if tr[i] and not te[i]:     # bootstrap time-limit truncation from the true final obs
                        with torch.no_grad():
                            rn[i] += pc["gamma"] * agent.value(torch.as_tensor(self.obs_rms.norm(fo[None]), device=dev)).item()
                    done_eps.append((ep_ret[i], info[i]["success"], info[i]["level"], info[i]["T"]))
                    ep_ret[i] = disc[i] = 0
                self.curr.update([(info[i]["success"], info[i]["level"]) for i in final])
                B["obs"][t], B["z"][t], B["lp"][t], B["v"][t] = x.cpu().numpy(), z.cpu().numpy(), lp.cpu().numpy(), v.cpu().numpy()
                B["r"][t], B["d"][t] = rn, te | tr
            with torch.no_grad():
                nv = agent.value(torch.as_tensor(self.obs_rms.norm(o), device=dev)).cpu().numpy()
            adv, last = np.zeros((T, N), np.float32), 0
            for t in reversed(range(T)):
                nextv = nv if t == T - 1 else B["v"][t + 1]
                nt = 1.0 - B["d"][t]
                delta = B["r"][t] + pc["gamma"] * nextv * nt - B["v"][t]
                adv[t] = last = delta + pc["gamma"] * pc["lam"] * nt * last
            ret = adv + B["v"]
            flat = lambda a: torch.as_tensor(a.reshape(N * T, *a.shape[2:]), device=dev)
            bo, bz, blp, badv, bret = flat(B["obs"]), flat(B["z"]), flat(B["lp"]), flat(adv), flat(ret)
            stats = []
            for _ in range(pc["epochs"]):
                perm = torch.randperm(N * T, device=dev)
                for i in range(0, N * T, pc["minibatch"]):
                    mb = perm[i:i + pc["minibatch"]]
                    dist = agent.dist(bo[mb])
                    nlp = dist.log_prob(bz[mb]).sum(-1)
                    ratio = (nlp - blp[mb]).exp()
                    a_ = (badv[mb] - badv[mb].mean()) / (badv[mb].std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - pc["clip"], 1 + pc["clip"])).mean()
                    vl = 0.5 * ((agent.value(bo[mb]) - bret[mb]) ** 2).mean()
                    ent = dist.entropy().sum(-1).mean()
                    loss = pg + pc["vf_coef"] * vl - pc["ent_coef"] * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), pc["max_grad_norm"])
                    opt.step()
                    stats.append((pg.item(), vl.item(), ent.item()))
            row = dict(env_steps=steps, update=upd, sps=int(steps / (time.time() - self.t0)),
                       pg_loss=np.mean([s[0] for s in stats]), v_loss=np.mean([s[1] for s in stats]),
                       entropy=np.mean([s[2] for s in stats]), std=agent.logstd.exp().mean().item())
            if done_eps:
                row.update(train_return=np.mean([e[0] for e in done_eps]), train_success=np.mean([e[1] for e in done_eps]),
                           train_ep_len=np.mean([e[3] for e in done_eps]))
                done_eps = []
            nets = dict(agent=agent)
            self.maybe_eval(row, agent, nets, final=upd == n_updates - 1)
            self.log(row)

    # ------------------------------------------------------------------ SAC
    def sac(self):
        sc, tc = self.cfg["sac"], self.cfg["train"]
        dev, N, D = self.device, tc["num_envs"], self.dec.dim
        actor = SACActor(self.obs_dim, D, sc, self.z_bound).to(dev)
        critic, target = Critic(self.obs_dim, D, sc).to(dev), Critic(self.obs_dim, D, sc).to(dev)
        target.load_state_dict(critic.state_dict())
        log_alpha = torch.tensor(np.log(sc["init_alpha"]), device=dev, requires_grad=True)
        target_ent = -float(D) * sc["target_entropy_scale"]
        a_opt = torch.optim.Adam(actor.parameters(), lr=sc["lr"])
        c_opt = torch.optim.Adam(critic.parameters(), lr=sc["lr"])
        al_opt = torch.optim.Adam([log_alpha], lr=sc["lr"])
        cap = sc["buffer_size"]
        buf = dict(o=np.zeros((cap, self.obs_dim), np.float32), z=np.zeros((cap, D), np.float32),
                   r=np.zeros(cap, np.float32), o2=np.zeros((cap, self.obs_dim), np.float32), d=np.zeros(cap, np.float32))
        ptr, size = 0, 0
        o, c = self.venv.reset()
        steps, self.next_eval, it = 0, 0, 0
        ep_ret, done_eps, stats = np.zeros(N), [], []
        gamma = sc["gamma"]
        while steps < tc["total_env_steps"]:
            self.obs_rms.update(o)
            if steps < sc["random_steps"]:
                z = np.clip(np.random.randn(N, D) * sc["random_sigma"], -self.z_bound, self.z_bound).astype(np.float32)
                if self.dec.kind == "full":
                    z = np.random.uniform(-1, 1, (N, D)).astype(np.float32)
            else:
                with torch.no_grad():
                    z = actor.act(torch.as_tensor(self.obs_rms.norm(o), device=dev), deterministic=False).cpu().numpy()
            o2, c2, r, te, tr, info, final = self.venv.step(self.dec(z, c))
            steps += N * self.dec.chunk
            ep_ret += r
            nxt = o2.copy()
            for i, fo in final.items():
                nxt[i] = fo
                done_eps.append((ep_ret[i], info[i]["success"], info[i]["level"], info[i]["T"]))
                ep_ret[i] = 0
            self.curr.update([(info[i]["success"], info[i]["level"]) for i in final])
            idx = (ptr + np.arange(N)) % cap
            buf["o"][idx], buf["z"][idx], buf["r"][idx], buf["o2"][idx], buf["d"][idx] = o, z, r * sc["reward_scale"], nxt, te
            ptr, size = (ptr + N) % cap, min(size + N, cap)
            o, c = o2, c2
            if steps >= sc["learning_starts"]:
                for _ in range(max(1, int(round(sc["utd"] * N)))):
                    j = np.random.randint(0, size, sc["batch_size"])
                    bo = torch.as_tensor(self.obs_rms.norm(buf["o"][j]), device=dev)
                    bo2 = torch.as_tensor(self.obs_rms.norm(buf["o2"][j]), device=dev)
                    bz, br, bd = (torch.as_tensor(buf[k][j], device=dev) for k in ("z", "r", "d"))
                    alpha = log_alpha.exp().detach()
                    with torch.no_grad():
                        z2, lp2 = actor(bo2)
                        q1t, q2t = target(bo2, z2)
                        y = br + gamma * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
                    q1, q2 = critic(bo, bz)
                    c_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
                    c_opt.zero_grad()
                    c_loss.backward()
                    c_opt.step()
                    it += 1
                    if it % sc["actor_every"] == 0:
                        zn, lp = actor(bo)
                        q = torch.min(*critic(bo, zn))
                        a_loss = (alpha * lp - q).mean()
                        a_opt.zero_grad()
                        a_loss.backward()
                        a_opt.step()
                        al_loss = -(log_alpha * (lp.detach() + target_ent)).mean()
                        al_opt.zero_grad()
                        al_loss.backward()
                        al_opt.step()
                        stats.append((c_loss.item(), a_loss.item(), log_alpha.exp().item(), -lp.mean().item()))
                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), target.parameters()):
                            pt.mul_(1 - sc["tau"]).add_(sc["tau"] * p)
            if steps // tc["log_every"] != (steps - N * self.dec.chunk) // tc["log_every"] or steps >= tc["total_env_steps"]:
                row = dict(env_steps=steps, updates=it, sps=int(steps / (time.time() - self.t0)))
                if stats:
                    s = np.array(stats)
                    row.update(q_loss=s[:, 0].mean(), pi_loss=s[:, 1].mean(), alpha=s[-1, 2], entropy=s[:, 3].mean())
                    stats = []
                if done_eps:
                    row.update(train_return=np.mean([e[0] for e in done_eps]), train_success=np.mean([e[1] for e in done_eps]),
                           train_ep_len=np.mean([e[3] for e in done_eps]))
                    done_eps = []
                nets = dict(actor=actor, critic=critic)
                self.maybe_eval(row, actor, nets, final=steps >= tc["total_env_steps"])
                self.log(row)

    def close(self):
        self.log.finish()
        self.venv.close()
        self.eval_venv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="latact/configs/grasp_rl.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    tc = cfg["train"]
    torch.set_num_threads(tc.get("torch_threads", 4))
    np.random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])
    ck = str(cfg["decoder"]["checkpoint"]).rstrip("/").replace(".pt", "")
    ck = os.path.basename(os.path.dirname(ck)) if os.path.basename(ck) == "vae" else os.path.basename(ck)
    out = cfg["logging"]["out_dir"].format(task=cfg.get("task", "relocate"), algo=cfg["algo"], decoder=ck, seed=tc["seed"], time=time.strftime("%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    tr = Trainer(cfg, out)
    try:
        getattr(tr, cfg["algo"])()
    finally:
        tr.close()


if __name__ == "__main__":
    main()
