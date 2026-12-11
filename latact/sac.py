"""SAC (single process) acting through a frozen action representation, from the default Adroit start state.

Baseline for two comparisons:
  * vs latact/ppo.py      -- same env (default Adroit reset + reward), obs, VecEnv, eval metrics and train.csv columns
  * vs latact/grasp_rl.py -- same SAC networks (SACActor / Critic imported from there) and the same default SAC
                             hyperparameters (grasp_rl.yaml `sac:` + `train.num_envs`), but episodes start from the
                             env's own reset instead of a perturbed pre-grasp frame next to the object

  z ~ pi(. | obs_policy) (tanh-squashed to [-z_clip, z_clip]),  actions = clip(decode(z, cond), -1, 1)
  A chunked decoder (H > 1) runs one z for H env steps; the transition reward is the sum over the chunk.

Usage:
  python -m latact.sac --task relocate --rep full --seed 0 --out runs/sac_full
  python -m latact.sac --task relocate --rep hf://theOman/CSC2626_Project/Owen_checkpoints/reps/relocate/vae_none_z8_b0.001_H4.pt --out runs/sac_vae
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from latact.action_reps import RepeatRep, load_rep
from latact.envs import SUCCESS_STEPS
from latact.grasp_rl import Critic, RunningMeanStd, SACActor
from latact.ppo import ACT_DIM, VecEnv

ACT_DIM = {**ACT_DIM, "door": 28, "hammer": 26}


def decode(rep, z, cond, device):
    """z (N, dim), cond (N, c) -> actions (N, chunk, act_dim) in [-1, 1]."""
    with torch.no_grad():
        a = rep.decode(torch.as_tensor(z, dtype=torch.float32, device=device),
                       torch.as_tensor(cond, dtype=torch.float32, device=device))
    return a.clamp(-1, 1).cpu().numpy().reshape(len(z), getattr(rep, "chunk", 1), -1)


def step_chunk(env, acts):
    """Run each env's action chunk (N, H, act_dim) until its episode ends; finished envs auto-reset and drop the rest
    of their chunk. Returns stacked obs, summed reward, term, trunc, success of the last executed step, goal-steps
    within the chunk, and {env index: true final policy obs} of finished episodes."""
    N, H = acts.shape[:2]
    obs, R, G = [], np.zeros(N, np.float32), np.zeros(N)
    term, trunc, succ, final = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N), {}
    for i, e in enumerate(env.envs):
        for h in range(H):
            o, r, te, tr, info = e.step(acts[i, h])
            R[i] += r
            G[i] += info["success"]
            succ[i], term[i], trunc[i] = info["success"], te, tr
            if te or tr:
                final[i] = o["policy"]
                o, _ = e.reset()
                break
        obs.append(o)
    return env._stack(obs), R, term, trunc, succ, G, final


@torch.no_grad()
def evaluate(actor, rep, obs_rms, args, n_episodes, device, seed=10_000):
    env = VecEnv(args.task, n_episodes, args.obs_mode, rep.cond_mode, seed)
    o = env.reset()
    ret, goal, last = np.zeros(n_episodes), np.zeros(n_episodes), np.zeros(n_episodes)
    done = np.zeros(n_episodes, bool)
    while not done.all():
        z = actor.act(torch.as_tensor(obs_rms.norm(o["policy"]), device=device)).cpu().numpy()
        o, r, te, tr, s, g, _ = step_chunk(env, decode(rep, z, o["cond"], device))
        live = ~done
        ret[live] += r[live]
        goal[live] += g[live]
        last[live] = s[live]
        done |= te | tr
    return dict(eval_return=ret.mean(), eval_success=(goal > SUCCESS_STEPS[args.task]).mean(),
                eval_any_success=(goal > 0).mean(), eval_final_success=last.mean(), eval_goal_steps=goal.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="relocate")
    p.add_argument("--obs_mode", default="std")
    p.add_argument("--rep", default="full", help="'full', a .pt path, or an hf:// representation checkpoint")
    p.add_argument("--repeat", type=int, default=1, help="action repeat on top of the decoder (grasp_rl decoder.repeat)")
    p.add_argument("--z_clip", type=float, default=3.0, help="|z| bound of the tanh policy for latent reps (full: 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=10_000_000, help="env steps (same budget as ppo.py)")
    p.add_argument("--num_envs", type=int, default=32)
    # SAC hyperparameters: grasp_rl.yaml `sac:` defaults
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97, help="per policy step (one decoded chunk)")
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--buffer_size", type=int, default=2_000_000)
    p.add_argument("--utd", type=float, default=0.5, help="gradient updates per collected transition")
    p.add_argument("--actor_every", type=int, default=1)
    p.add_argument("--learning_starts", type=int, default=50_000, help="env steps")
    p.add_argument("--random_steps", type=int, default=50_000, help="env steps of random z at the start")
    p.add_argument("--random_sigma", type=float, default=1.0)
    p.add_argument("--init_alpha", type=float, default=0.1)
    p.add_argument("--target_entropy_scale", type=float, default=1.0)
    p.add_argument("--reward_scale", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--eval_every", type=int, default=500_000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--log_every", type=int, default=100_000, help="env steps between log rows")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch_threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.set_num_threads(args.torch_threads)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    path = args.rep
    if path.startswith("hf://"):
        from latact.llm_agent import resolve
        path = resolve(path, None)
    rep = load_rep(path, ACT_DIM[args.task])
    rep = (RepeatRep(rep, args.repeat) if args.repeat > 1 else rep).to(device)
    for q in rep.parameters():
        q.requires_grad_(False)
    chunk = getattr(rep, "chunk", 1)
    z_bound = 1.0 if rep.kind == "full" else args.z_clip

    env = VecEnv(args.task, args.num_envs, args.obs_mode, rep.cond_mode, args.seed)
    o = env.reset()
    obs_dim, N, D = o["policy"].shape[1], args.num_envs, rep.dim
    sc = dict(hidden=args.hidden, layers=args.layers)
    actor = SACActor(obs_dim, D, sc, z_bound).to(device)
    critic, target = Critic(obs_dim, D, sc).to(device), Critic(obs_dim, D, sc).to(device)
    target.load_state_dict(critic.state_dict())
    log_alpha = torch.tensor(np.log(args.init_alpha), device=device, requires_grad=True)
    target_ent = -float(D) * args.target_entropy_scale
    a_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    c_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    al_opt = torch.optim.Adam([log_alpha], lr=args.lr)
    obs_rms = RunningMeanStd(obs_dim)
    print(f"task={args.task} obs={args.obs_mode}({obs_dim}) rep={rep.kind}/{rep.cond_mode} z_dim={D} chunk={chunk} "
          f"z_bound={z_bound} device={device}", flush=True)

    cap = args.buffer_size
    buf = dict(o=np.zeros((cap, obs_dim), np.float32), z=np.zeros((cap, D), np.float32), r=np.zeros(cap, np.float32),
               o2=np.zeros((cap, obs_dim), np.float32), d=np.zeros(cap, np.float32))
    ptr = size = 0
    ep_ret, ep_goal = np.zeros(N), np.zeros(N)
    done_eps, stats = [], []
    flog = open(f"{args.out}/train.csv", "w", newline="")
    wlog = None
    step, it, next_eval, best_eval, t0 = 0, 0, 0, -np.inf, time.time()

    while step < args.total_steps:
        obs_rms.update(o["policy"])
        if step < args.random_steps:
            if rep.kind == "full":
                z = np.random.uniform(-1, 1, (N, D)).astype(np.float32)
            else:
                z = np.clip(np.random.randn(N, D) * args.random_sigma, -z_bound, z_bound).astype(np.float32)
        else:
            with torch.no_grad():
                z = actor.act(torch.as_tensor(obs_rms.norm(o["policy"]), device=device), deterministic=False).cpu().numpy()
        o_prev = o["policy"].copy()
        o, r, te, tr, s, g, final = step_chunk(env, decode(rep, z, o["cond"], device))
        step += N * chunk
        ep_ret += r
        ep_goal += g
        nxt = o["policy"].copy()
        for i, fo in final.items():
            nxt[i] = fo
            done_eps.append((ep_ret[i], ep_goal[i], s[i]))
            ep_ret[i] = ep_goal[i] = 0
        idx = (ptr + np.arange(N)) % cap
        buf["o"][idx], buf["z"][idx], buf["r"][idx], buf["o2"][idx], buf["d"][idx] = o_prev, z, r * args.reward_scale, nxt, te
        ptr, size = (ptr + N) % cap, min(size + N, cap)

        if step >= args.learning_starts:
            for _ in range(max(1, int(round(args.utd * N)))):
                j = np.random.randint(0, size, args.batch_size)
                bo = torch.as_tensor(obs_rms.norm(buf["o"][j]), device=device)
                bo2 = torch.as_tensor(obs_rms.norm(buf["o2"][j]), device=device)
                bz, br, bd = (torch.as_tensor(buf[k][j], device=device) for k in ("z", "r", "d"))
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    z2, lp2 = actor(bo2)
                    q1t, q2t = target(bo2, z2)
                    y = br + args.gamma * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
                q1, q2 = critic(bo, bz)
                c_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
                c_opt.zero_grad()
                c_loss.backward()
                c_opt.step()
                it += 1
                if it % args.actor_every == 0:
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
                    for p_, pt in zip(critic.parameters(), target.parameters()):
                        pt.mul_(1 - args.tau).add_(args.tau * p_)

        last_iter = step >= args.total_steps
        if step // args.log_every == (step - N * chunk) // args.log_every and not last_iter:
            continue
        row = dict(step=step, updates=it, sps=int(step / (time.time() - t0)))
        if stats:
            st = np.array(stats)
            row.update(q_loss=st[:, 0].mean(), pi_loss=st[:, 1].mean(), alpha=st[-1, 2], entropy=st[:, 3].mean())
            stats = []
        row["n_eps"] = len(done_eps)
        if done_eps:
            R, G, L = map(np.array, zip(*done_eps))
            row.update(train_return=R.mean(), train_success=(G > SUCCESS_STEPS[args.task]).mean(),
                       train_any_success=(G > 0).mean(), train_final_success=L.mean())
            done_eps = []
        if step >= next_eval or last_iter:
            row.update(evaluate(actor, rep, obs_rms, args, args.eval_episodes, device))
            next_eval += args.eval_every
            ck = dict(actor=actor.state_dict(), critic=critic.state_dict(), log_alpha=log_alpha.item(),
                      obs_rms=(obs_rms.mean, obs_rms.var, obs_rms.count), args=vars(args))
            torch.save(ck, f"{args.out}/last.pt")
            score = row["eval_success"] + 1e-6 * row["eval_return"]
            if score > best_eval:
                best_eval = score
                torch.save(ck, f"{args.out}/best.pt")
        print(" ".join(f"{k}={v:.3g}" if isinstance(v, (float, np.floating)) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        if wlog is None:
            keys = list(row.keys()) + [k for k in ["q_loss", "pi_loss", "alpha", "entropy",
                                                     "train_return", "train_success", "train_any_success",
                                                     "train_final_success", "eval_return", "eval_success",
                                                     "eval_any_success", "eval_final_success", "eval_goal_steps"]
                                       if k not in row]
            wlog = csv.DictWriter(flog, fieldnames=keys, extrasaction="ignore")
            wlog.writeheader()
        wlog.writerow(row)
        flog.flush()


if __name__ == "__main__":
    main()
