"""Render still frames of one CPU-simulator rollout of a trained policy (for paper figures).
  MUJOCO_GL=egl python scripts/render_frames.py --ckpt runs_gpu/.../best.pkl --out media/frames/door --steps 0 40 80 160
Writes <out>_<step>.png (1200x900) and prints whether the episode succeeded.
"""
import argparse
import os

import imageio
import numpy as np
import torch

from latact.envs import SUCCESS_STEPS, make_env
from latact.viz import _acts, load_policy


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    args, rep, agent, rms = load_policy(a.ckpt)
    env = make_env(args["task"], args["obs_mode"], rep.cond_mode, render=True, width=1200, height=900)
    o, _ = env.reset(seed=a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t, goal, done = 0, 0.0, False
    want = set(a.steps)
    if 0 in want:
        imageio.imwrite(f"{a.out}_{0:03d}.png", env.render())
    while not done:
        for act in _acts(rep, agent, rms, o)[1]:
            o, r, te, tr, info = env.step(act)
            t += 1
            goal += info["success"]
            done = te or tr
            if t in want:
                imageio.imwrite(f"{a.out}_{t:03d}.png", env.render())
            if done:
                break
    print(a.out, "success" if goal > SUCCESS_STEPS[args["task"]] else "FAIL", f"goal_steps={goal:.0f}")


if __name__ == "__main__":
    main()
