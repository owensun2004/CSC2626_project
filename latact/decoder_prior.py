"""How much of a 'policy' is the frozen decoder by itself (no RL)?
Rolls out z = 0 (decoder mean) and z ~ N(0, I) (prior samples) on the CPU env for every representation.
  python -m latact.decoder_prior --out media/decoder_prior.json
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch

from latact.action_reps import load_rep
from latact.envs import ACT_DIM, SUCCESS_STEPS, make_env

REPS = {"full": "full", "pca8": "reps/{t}/pca_k8.pt", "dct8": "reps/{t}/dct_k8.pt"}
REPS.update({f"vae8{c}": f"reps/{{t}}/vae_{c}_z8_b0.001.pt" for c in ["none", "hand", "proprio", "std", "priv_approx", "priv"]})
ACT = ACT_DIM


@torch.no_grad()
def run(job):
    task, name, mode, n, subdir = job
    torch.set_num_threads(1)
    path = REPS[name].format(t=task)
    if subdir and path != "full":
        from pathlib import Path
        path = str(Path(path).parent / subdir / Path(path).name)
    rep = load_rep(path, ACT[task])
    rng = np.random.RandomState(0)
    goals, rets = [], []
    for i in range(n):
        env = make_env(task, "std", rep.cond_mode)
        o, _ = env.reset(seed=70_000 + i)
        g = ret = 0.0
        done = False
        while not done:
            z = np.zeros((1, rep.dim), np.float32) if mode == "z0" else rng.randn(1, rep.dim).astype(np.float32)
            a = rep.decode(torch.as_tensor(z), torch.as_tensor(o["cond"][None])).clamp(-1, 1)[0].numpy()
            o, r, te, tr, info = env.step(a)
            g += info["success"]
            ret += r
            done = te or tr
        goals.append(g)
        rets.append(ret)
    return task, name, mode, float((np.array(goals) > SUCCESS_STEPS[task]).mean()), float(np.mean(rets))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="+", choices=list(ACT), default=["relocate", "pen"])
    p.add_argument("--reps", default=",".join(REPS))
    p.add_argument("--rep_subdir", default="")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    jobs = [(t, r, m, a.n, a.rep_subdir) for t in a.tasks for r in a.reps.split(",") for m in ["z0", "zrand"]]
    out = {}
    with Pool(a.jobs) as pool:
        for t, r, m, s, ret in pool.imap_unordered(run, jobs):
            out.setdefault(t, {}).setdefault(r, {})[m] = dict(success=s, ret=ret)
            print(t, r, m, s, round(ret), flush=True)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
