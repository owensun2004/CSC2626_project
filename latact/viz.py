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

from latact.action_reps import RepeatRep, load_rep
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
        rep = load_rep(a["rep"], ACT_DIM[a["task"]])
        if a.get("repeat", 1) > 1:
            rep = RepeatRep(rep, a["repeat"])
        return a, rep, _NumpyPolicy(ck["params"]), _NpRMS(ck["obs_rms"])

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    rep = load_rep(a["rep"], ACT_DIM[a["task"]])
    sd = ck["agent"]
    agent = Agent(sd["actor.0.weight"].shape[1], rep.dim)
    agent.load_state_dict(sd)
    rms = RunningMeanStd(sd["actor.0.weight"].shape[1])
    rms.mean, rms.var, rms.count = ck["obs_rms"]
    return a, rep, agent, rms


def _acts(rep, agent, rms, o):
    """Policy decision at obs o -> (z, list of the actions to execute: 1, or H for a chunked VAE)."""
    z = agent.actor(torch.as_tensor(rms.norm(o["policy"][None])))
    a = rep.decode(z, torch.as_tensor(o["cond"][None])).clamp(-1, 1)[0].numpy()
    return z, list(a.reshape(getattr(rep, "chunk", 1), -1))


@torch.no_grad()
def policy_video(ckpt, out, n=4, seed=123):
    a, rep, agent, rms = load_policy(ckpt)
    eps, oks = [], []
    for i in range(n):
        env = make_env(a["task"], a["obs_mode"], rep.cond_mode, render=True, width=W, height=W)
        o, _ = env.reset(seed=seed + i)
        frames, goal, done = [env.render().copy()], 0, False
        while not done:
            for act in _acts(rep, agent, rms, o)[1]:
                o, r, te, tr, info = env.step(act)
                goal += info["success"]
                done = te or tr
                frames.append(env.render().copy())
                if done:
                    break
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
            for act in _acts(rep, agent, rms, o)[1]:
                o, r, te, tr, info = env.step(act)
                goal += info["success"]
                ret += r
                done = te or tr
                if done:
                    break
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


OBS_GROUPS = {"relocate": [("hand joints", 0, 30), ("palm-ball", 30, 33), ("palm-target", 33, 36), ("ball-target", 36, 39)],
              "pen": [("hand joints", 0, 24), ("pen pos", 24, 27), ("pen vel", 27, 33), ("pen dir", 33, 36), ("goal dir", 36, 39),
                      ("pos err", 39, 42), ("dir err", 42, 45)]}
ACT_GROUPS = {"relocate": [("arm xyz", 0, 3), ("arm rot", 3, 6), ("wrist", 6, 8), ("index", 8, 12), ("middle", 12, 16),
                           ("ring", 16, 20), ("little", 20, 25), ("thumb", 25, 30)],
              "pen": [("wrist", 0, 2), ("index", 2, 6), ("middle", 6, 10), ("ring", 10, 14), ("little", 14, 19), ("thumb", 19, 24)]}


def _group_ticks(ax, groups):
    for _, a, b in groups[1:]:
        ax.axhline(a - 0.5, color="w", lw=0.8)
    ax.set_yticks([(a + b - 1) / 2 for _, a, b in groups], [g for g, _, _ in groups], fontsize=7)


@torch.no_grad()
def anatomy(ckpt, out, seed=123, title=None):
    """One rollout: frames / what the policy sees (std part of obs) / the latent z it outputs / decoded joint targets."""
    a, rep, agent, rms = load_policy(ckpt)
    task = a["task"]
    env = make_env(task, a["obs_mode"], rep.cond_mode, render=True, width=W, height=W)
    o, _ = env.reset(seed=seed)
    frames, Z, A, O, S = [env.render().copy()], [], [], [], []
    done = False
    while not done:
        z, acts = _acts(rep, agent, rms, o)
        for act in acts:  # chunked VAE: the same z is held for its H actions
            O.append(o["policy"][: OBS_GROUPS[task][-1][2]])
            Z.append(z[0].numpy())
            A.append(act)
            o, r, te, tr, info = env.step(act)
            S.append(info["success"])
            frames.append(env.render().copy())
            done = te or tr
            if done:
                break
    Z, A, O, T = np.array(Z), np.array(A), np.array(O), len(A)
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.25, 1, 0.8, 1.1])
    for k, t in enumerate(np.linspace(0, T, 6).astype(int)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(frames[t])
        ax.set_title(f"t={t}" + (" (goal)" if t > 0 and S[t - 1] else ""), fontsize=9)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    On = (O - O.mean(0)) / (O.std(0) + 1e-6)
    ax.imshow(On.T, aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5, interpolation="nearest")
    _group_ticks(ax, OBS_GROUPS[task])
    extra = {"std": "", "priv": f"  (+{rms.mean.shape[0] - O.shape[1]} privileged dims not shown: full qpos/qvel, touch sensors)"}.get(a["obs_mode"], "")
    ax.set_title(f"INPUT to policy: obs={a['obs_mode']} ({rms.mean.shape[0]}-D), per-dim z-scored over episode" + extra, fontsize=9, loc="left")
    ax.set_xticks([])
    ax = fig.add_subplot(gs[2, :])
    if rep.kind == "full":
        ax.text(0.5, 0.5, f"no latent: policy outputs the {A.shape[1]}-D joint targets directly", ha="center", va="center", fontsize=11)
        ax.axis("off")
    else:
        ax.plot(Z, lw=1)
        ax.set_xlim(0, T)
        ax.set_ylabel("z_i")
        ax.grid(alpha=0.3)
        cond = {"none": "nothing", "hand": "hand joints", "std": "std obs", "priv": "priv obs", "proprio": "hand+goal"}.get(rep.cond_mode, rep.cond_mode)
        ax.set_title(f"OUTPUT of policy: latent z ({Z.shape[1]}-D, prior N(0,I)); frozen {rep.kind.upper()} decoder (conditioned on {cond}) maps it to joint targets",
                     fontsize=9, loc="left")
    ax = fig.add_subplot(gs[3, :])
    ax.imshow(A.T, aspect="auto", cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
    _group_ticks(ax, ACT_GROUPS[task])
    ax.set_xlabel("env step (10 ms each; episode = 200 steps = 2 s)")
    ax.set_title(f"ACTION sent to sim: {A.shape[1]} joint position targets in [-1, 1] (normalized actuator range)", fontsize=9, loc="left")
    fig.suptitle(title or ckpt, fontsize=11)
    plt.tight_layout()
    plt.savefig(out, dpi=85)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["demo", "policy", "traverse", "evalcpu", "anatomy"])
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
    elif a.what == "anatomy":
        anatomy(a.ckpt, a.out)
    elif a.what == "policy":
        print("success", policy_video(a.ckpt, a.out))
    else:
        traverse(a.task, a.reps.split(","), a.demos, a.out)
