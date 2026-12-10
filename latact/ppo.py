"""PPO (CleanRL-style, single process) acting through a frozen action representation.

  z ~ pi(. | obs_policy),  a = clip(decode(z, cond), -1, 1)   (proposal Eq. 7; logprob is of z)

Usage:
  python -m latact.ppo --task relocate --obs_mode std --rep full --seed 0 --out runs/x
  python -m latact.ppo --task pen --obs_mode priv --rep reps/pen/vae_hand_z8_b0.01.pt --out runs/y
  add --bc_demos data/pen_human.npz for BC initialization of the policy mean in the latent space
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from latact.action_reps import load_rep
from latact.envs import ACT_DIM, REWARD_VERSION, SUCCESS_STEPS, make_env



class VecEnv:
    """Minimal synchronous vector env with same-step reset; returns the final policy obs for bootstrapping."""

    def __init__(self, task, n, obs_mode, cond_mode, seed):
        self.envs = [make_env(task, obs_mode, cond_mode) for _ in range(n)]
        self.seed, self.n = seed, n

    def reset(self):
        obs = [e.reset(seed=self.seed * 1000 + i)[0] for i, e in enumerate(self.envs)]
        return self._stack(obs)

    @staticmethod
    def _stack(obs):
        return {k: np.stack([o[k] for o in obs]) for k in obs[0]}

    def step(self, actions):
        obs, rew, term, trunc, succ, final = [], [], [], [], [], {}
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, info = e.step(a)
            succ.append(info["success"])
            if te or tr:
                final[i] = o["policy"]
                o, _ = e.reset()
            obs.append(o)
            rew.append(r)
            term.append(te)
            trunc.append(tr)
        return self._stack(obs), np.array(rew, np.float32), np.array(term), np.array(trunc), np.array(succ), final


class RunningMeanStd:
    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class Agent(nn.Module):
    def __init__(self, obs_dim, z_dim, hidden=256, init_logstd=0.0):
        super().__init__()
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, 1, 1.0))
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, z_dim, 0.01))
        self.logstd = nn.Parameter(torch.full((z_dim,), float(init_logstd)))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.logstd.exp().expand(x.shape[0], -1))


def bc_init(agent, rep, obs_rms, demos_path, obs_mode, epochs, device, val_episodes=0, split_seed=0):
    from latact.demos import load_demos
    d = load_demos(demos_path, rep.cond_mode, obs_mode, val_episodes=val_episodes, seed=split_seed)["train"]
    obs, a, c = d["obs"], d["a"], d["cond"]
    obs_rms.update(obs)
    with torch.no_grad():
        z = rep.encode(torch.as_tensor(a), torch.as_tensor(c)).numpy()
    X, Z = torch.as_tensor(obs_rms.norm(obs), device=device), torch.as_tensor(z, device=device)
    opt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 256):
            idx = perm[i : i + 256]
            loss = ((agent.actor(X[idx]) - Z[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"BC init done: final latent MSE {loss.item():.4f} (z std {Z.std().item():.3f})", flush=True)


@torch.no_grad()
def evaluate(agent, rep, obs_rms, args, n_episodes, device, seed=10_000):
    env = VecEnv(args.task, n_episodes, args.obs_mode, rep.cond_mode, seed)
    o = env.reset()
    ret, goal, last = np.zeros(n_episodes), np.zeros(n_episodes), np.zeros(n_episodes)
    done = np.zeros(n_episodes, bool)
    while not done.all():
        z = agent.actor(torch.as_tensor(obs_rms.norm(o["policy"]), device=device))
        a = rep.decode(z, torch.as_tensor(o["cond"], device=device)).clamp(-1, 1).cpu().numpy()
        o, r, te, tr, s, _ = env.step(a)
        live = ~done
        ret[live] += r[live]
        goal[live] += s[live]
        last[live] = s[live]
        done |= te | tr
    return dict(eval_return=ret.mean(), eval_success=(goal > SUCCESS_STEPS[args.task]).mean(),
                eval_any_success=(goal > 0).mean(), eval_final_success=last.mean(), eval_goal_steps=goal.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="relocate")
    p.add_argument("--obs_mode", default="std")
    p.add_argument("--rep", default="full", help="'full' or path to a saved representation .pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=10_000_000)
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--num_steps", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.0)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=None)
    p.add_argument("--init_logstd", type=float, default=0.0)
    p.add_argument("--bc_demos", default=None)
    p.add_argument("--bc_epochs", type=int, default=200)
    p.add_argument("--bc_val_episodes", type=int, default=0)
    p.add_argument("--demo_split_seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=500_000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.reward_version = REWARD_VERSION

    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cpu"

    rep = load_rep(args.rep, ACT_DIM[args.task]).to(device)
    for q in rep.parameters():
        q.requires_grad_(False)
    env = VecEnv(args.task, args.num_envs, args.obs_mode, rep.cond_mode, args.seed)
    o = env.reset()
    obs_dim = o["policy"].shape[1]
    agent = Agent(obs_dim, rep.dim, init_logstd=args.init_logstd).to(device)
    obs_rms, ret_rms = RunningMeanStd(obs_dim), RunningMeanStd(())
    if args.bc_demos:
        bc_init(agent, rep, obs_rms, args.bc_demos, args.obs_mode, args.bc_epochs, device,
                args.bc_val_episodes, args.demo_split_seed)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    print(f"task={args.task} obs={args.obs_mode}({obs_dim}) rep={rep.kind}/{rep.cond_mode} z_dim={rep.dim}", flush=True)

    N, T = args.num_envs, args.num_steps
    n_updates = args.total_steps // (N * T)
    buf_obs = np.zeros((T, N, obs_dim), np.float32)
    buf_z, buf_lp = np.zeros((T, N, rep.dim), np.float32), np.zeros((T, N), np.float32)
    buf_r, buf_d, buf_v = (np.zeros((T, N), np.float32) for _ in range(3))
    ep_ret, ep_goal, disc_ret = np.zeros(N), np.zeros(N), np.zeros(N)
    flog = open(f"{args.out}/train.csv", "w", newline="")
    wlog = None
    step, next_eval, best_eval, t0 = 0, 0, -1.0, time.time()

    for upd in range(n_updates):
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - upd / n_updates)
        done_eps = []
        for t in range(T):
            obs_rms.update(o["policy"])
            x = torch.as_tensor(obs_rms.norm(o["policy"]), device=device)
            with torch.no_grad():
                dist = agent.dist(x)
                z = dist.sample()
                lp = dist.log_prob(z).sum(-1)
                v = agent.value(x)
                a = rep.decode(z, torch.as_tensor(o["cond"], device=device)).clamp(-1, 1).cpu().numpy()
            o, r, te, tr, s, final = env.step(a)
            step += N
            ep_ret += r
            ep_goal += s
            # reward scaling by running std of discounted return (gym NormalizeReward)
            disc_ret = disc_ret * args.gamma + r
            ret_rms.update(disc_ret)
            rn = r / np.sqrt(ret_rms.var + 1e-8)
            if final:  # bootstrap truncated episodes from the true final observation
                idx = [i for i in final if tr[i] and not te[i]]
                if idx:
                    fo = torch.as_tensor(obs_rms.norm(np.stack([final[i] for i in idx])), device=device)
                    with torch.no_grad():
                        rn[idx] += args.gamma * agent.value(fo).cpu().numpy()
            for i in final:
                done_eps.append((ep_ret[i], ep_goal[i], s[i]))
                ep_ret[i] = ep_goal[i] = disc_ret[i] = 0
            buf_obs[t], buf_z[t], buf_lp[t], buf_v[t] = x.cpu().numpy(), z.cpu().numpy(), lp.cpu().numpy(), v.cpu().numpy()
            buf_r[t], buf_d[t] = rn, (te | tr)

        with torch.no_grad():
            nv = agent.value(torch.as_tensor(obs_rms.norm(o["policy"]), device=device)).cpu().numpy()
        adv, last = np.zeros_like(buf_r), 0
        for t in reversed(range(T)):
            nextv = nv if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * nextv * nonterm - buf_v[t]
            adv[t] = last = delta + args.gamma * args.lam * nonterm * last
        ret = adv + buf_v

        B = N * T
        bo, bz, blp, badv, bret, bv = (torch.as_tensor(x.reshape(B, *x.shape[2:]), device=device)
                                       for x in (buf_obs, buf_z, buf_lp, adv, ret, buf_v))
        stats = []
        for ep in range(args.epochs):
            perm = torch.randperm(B, device=device)
            for i in range(0, B, args.minibatch):
                mb = perm[i : i + args.minibatch]
                dist = agent.dist(bo[mb])
                nlp = dist.log_prob(bz[mb]).sum(-1)
                ratio = (nlp - blp[mb]).exp()
                a_ = badv[mb]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                vl = 0.5 * ((agent.value(bo[mb]) - bret[mb]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg + args.vf_coef * vl - args.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (nlp - blp[mb])).mean().item()
                stats.append((pg.item(), vl.item(), ent.item(), kl))
            if args.target_kl and kl > args.target_kl:
                break

        pg_, vl_, ent_, kl_ = np.mean(stats, 0)
        row = dict(step=step, update=upd, sps=int(step / (time.time() - t0)), pg_loss=pg_, v_loss=vl_, entropy=ent_,
                   approx_kl=kl_, std=agent.logstd.exp().mean().item(), n_eps=len(done_eps))
        if done_eps:
            R, G, L = map(np.array, zip(*done_eps))
            row.update(train_return=R.mean(), train_success=(G > SUCCESS_STEPS[args.task]).mean(),
                       train_any_success=(G > 0).mean(), train_final_success=L.mean())
        if step >= next_eval or upd == n_updates - 1:
            row.update(evaluate(agent, rep, obs_rms, args, args.eval_episodes, device))
            next_eval += args.eval_every
            ck = dict(agent=agent.state_dict(), obs_rms=(obs_rms.mean, obs_rms.var, obs_rms.count), args=vars(args))
            torch.save(ck, f"{args.out}/last.pt")
            score = row["eval_success"] + 1e-6 * row["eval_return"]
            if score > best_eval:
                best_eval = score
                torch.save(ck, f"{args.out}/best.pt")
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if wlog is None:
            keys = list(row.keys()) + [k for k in ["train_return", "train_success", "train_any_success", "train_final_success",
                                                     "eval_return", "eval_success", "eval_any_success", "eval_final_success",
                                                     "eval_goal_steps"] if k not in row]
            wlog = csv.DictWriter(flog, fieldnames=keys)
            wlog.writeheader()
        wlog.writerow(row)
        flog.flush()


if __name__ == "__main__":
    main()
