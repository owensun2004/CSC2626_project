"""Videos / images.
  python -m latact.viz demo     --task relocate --src raw_d4rl/relocate-human-v1.hdf5 --out media/relocate_demos.mp4
  python -m latact.viz policy   --ckpt runs/.../best.pt --out media/x.mp4
  python -m latact.viz traverse --task relocate --reps reps/relocate/pca_k8.pt,reps/relocate/vae_hand_z8_b0.001.pt --demos data/relocate_human.npz --out media/trav.png
"""
import argparse
import os

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from latact.action_reps import load_rep
from latact.envs import SUCCESS_STEPS, make_env

W = 320


def tile(frames_list, border=None):
    """frames_list: list of lists of HxWx3 frames (one per episode) -> list of 2x2-tiled frames."""
    L = max(len(f) for f in frames_list)
    padded = [f + [f[-1]] * (L - len(f)) for f in frames_list]
    if border is not None:
        for f, ok in zip(padded, border):
            col = np.array([40, 200, 40] if ok else [220, 50, 50], np.uint8)
            for fr in f:
                fr[:6], fr[-6:], fr[:, :6], fr[:, -6:] = col, col, col, col
    while len(padded) < 4:
        padded.append([np.zeros_like(padded[0][0])] * L)
    return [np.concatenate([np.concatenate([padded[0][t], padded[1][t]], 1),
                            np.concatenate([padded[2][t], padded[3][t]], 1)], 0) for t in range(L)]


def demo_video(task, src, out, n=4):
    from latact.demos import iter_demo_states

    env = make_env(task, render=True, width=W, height=W)
    env.reset(seed=0)
    eps = {}
    for e, t, _, _ in iter_demo_states(task, src, env, n):
        eps.setdefault(e, []).append(env.render().copy())
    imageio.mimsave(out, tile(list(eps.values())), fps=50)


class _NumpyPolicy:
    """GPU-trained (JAX, .pkl) policy evaluated with numpy/torch on the CPU simulator."""

    def __init__(self, params):
        self.pi = params["pi"]

    def actor(self, x):
        x = np.asarray(x, np.float32)
        for i, p in enumerate(self.pi):
            x = x @ p["w"] + p["b"]
            if i < len(self.pi) - 1:
                x = x / (1 + np.exp(-x))  # silu
        return torch.as_tensor(x)


class _NpRMS:
    def __init__(self, rms):
        self.mean, self.var = np.asarray(rms[0]), np.asarray(rms[1])

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def load_policy(ckpt):
    from latact.ppo import ACT_DIM, Agent, RunningMeanStd

    if ckpt.endswith(".pkl"):
        import pickle

        ck = pickle.load(open(ckpt, "rb"))
        a = ck["args"]
        return a, load_rep(a["rep"], ACT_DIM[a["task"]]), _NumpyPolicy(ck["params"]), _NpRMS(ck["obs_rms"])

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    rep = load_rep(a["rep"], ACT_DIM[a["task"]])
    sd = ck["agent"]
    agent = Agent(sd["actor.0.weight"].shape[1], rep.dim)
    agent.load_state_dict(sd)
    rms = RunningMeanStd(sd["actor.0.weight"].shape[1])
    rms.mean, rms.var, rms.count = ck["obs_rms"]
    return a, rep, agent, rms


@torch.no_grad()
def policy_video(ckpt, out, n=4, seed=123):
    a, rep, agent, rms = load_policy(ckpt)
    eps, oks = [], []
    for i in range(n):
        env = make_env(a["task"], a["obs_mode"], rep.cond_mode, render=True, width=W, height=W)
        o, _ = env.reset(seed=seed + i)
        frames, goal, done = [env.render().copy()], 0, False
        while not done:
            z = agent.actor(torch.as_tensor(rms.norm(o["policy"][None])))
            act = rep.decode(z, torch.as_tensor(o["cond"][None])).clamp(-1, 1)[0].numpy()
            o, r, te, tr, info = env.step(act)
            goal += info["success"]
            done = te or tr
            frames.append(env.render().copy())
        eps.append(frames)
        oks.append(goal > SUCCESS_STEPS[a["task"]])
    imageio.mimsave(out, tile(eps, oks), fps=50)
    return np.mean(oks)


@torch.no_grad()
def eval_cpu(ckpt, n=50, seed=50_000):
    """Deterministic evaluation of any checkpoint (CPU .pt or GPU .pkl) on the CPU MuJoCo env."""
    a, rep, agent, rms = load_policy(ckpt)
    goals, rets = [], []
    for i in range(n):
        env = make_env(a["task"], a["obs_mode"], rep.cond_mode)
        o, _ = env.reset(seed=seed + i)
        goal = ret = 0.0
        done = False
        while not done:
            z = agent.actor(torch.as_tensor(rms.norm(o["policy"][None])))
            act = rep.decode(z, torch.as_tensor(o["cond"][None])).clamp(-1, 1)[0].numpy()
            o, r, te, tr, info = env.step(act)
            goal += info["success"]
            ret += r
            done = te or tr
        goals.append(goal)
        rets.append(ret)
    goals = np.array(goals)
    return dict(cpu_success=float((goals > SUCCESS_STEPS[a["task"]]).mean()), cpu_return=float(np.mean(rets)),
                cpu_any_success=float((goals > 0).mean()))


@torch.no_grad()
def traverse(task, rep_paths, demos, out, t_frac=0.35, deltas=(-2, -1, 0, 1, 2), max_dims=4):
    """Hand pose commanded by decode(z0 + delta * e_i) at a fixed demo state (z0 = encoding of the demo action)."""
    d = np.load(demos)
    ep0 = d["episode"] == d["episode"][0]
    idx = np.where(ep0)[0][int(t_frac * ep0.sum())]
    env = make_env(task, render=True, width=240, height=240)
    env.reset(seed=0)
    u = env.unwrapped
    m = u.model
    act_mid, act_rng = m.actuator_ctrlrange.mean(1), 0.5 * (m.actuator_ctrlrange[:, 1] - m.actuator_ctrlrange[:, 0])
    qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    renderer = mujoco.Renderer(m, 240, 240)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.42, 200, -25

    def close_render():
        cam.lookat[:] = u.data.xpos[m.body("palm").id]
        renderer.update_scene(u.data, cam)
        return renderer.render()

    reps = [load_rep(p) for p in rep_paths]
    nrow = sum(min(r.dim, max_dims) for r in reps)
    fig, axes = plt.subplots(nrow, len(deltas), figsize=(2 * len(deltas), 2 * nrow))
    row = 0
    for p, rep in zip(rep_paths, reps):
        c = torch.as_tensor(d[f"feat_{rep.cond_mode}"][idx][None])
        z0 = rep.encode(torch.as_tensor(d["actions"][idx][None]), c)
        for i in range(min(rep.dim, max_dims)):
            for j, dl in enumerate(deltas):
                z = z0.clone()
                z[0, i] += dl
                a = rep.decode(z, c).clamp(-1, 1)[0].numpy()
                q = u.data.qpos.copy() * 0
                q[qadr] = act_mid + a * act_rng
                u.set_state(q, u.data.qvel * 0)
                ax = axes[row, j]
                ax.imshow(close_render())
                ax.set_xticks([]), ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{os.path.basename(p)[:-3]}\nz{i}", fontsize=7)
                if row == 0:
                    ax.set_title(f"z_i {dl:+d}")
            row += 1
    plt.tight_layout()
    plt.savefig(out, dpi=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["demo", "policy", "traverse", "evalcpu"])
    p.add_argument("--task")
    p.add_argument("--src")
    p.add_argument("--ckpt")
    p.add_argument("--reps")
    p.add_argument("--demos")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.what == "demo":
        demo_video(a.task, a.src, a.out)
    elif a.what == "evalcpu":
        import json

        r = eval_cpu(a.ckpt)
        print(json.dumps(r))
        json.dump(r, open(a.out, "w"))
    elif a.what == "policy":
        print("success", policy_video(a.ckpt, a.out))
    else:
        traverse(a.task, a.reps.split(","), a.demos, a.out)
