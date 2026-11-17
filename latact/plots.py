"""Plots.
  python -m latact.plots curves --runs runs/week1 --out media/week1_curves.png
  python -m latact.plots reps --reps reps --out media/rep_metrics.png
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASKS = ["relocate", "pen"]


def load_runs(root):
    """runs/<group>/<task>/<rep>/<obs>/s<seed>/train.csv -> dataframe of eval rows"""
    rows = []
    for f in glob.glob(f"{root}/**/train.csv", recursive=True):
        parts = os.path.relpath(f, root).split(os.sep)
        task, rep, obs, seed = parts[-5], parts[-4], parts[-3], parts[-2]
        df = pd.read_csv(f)
        df = df[df.eval_success.notna()]
        df = df.assign(task=task, rep=rep, obs=obs, seed=seed)
        rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def curves(roots, out, group="obs", metrics=("eval_success", "eval_return"), filt=None):
    df = pd.concat([load_runs(r) for r in roots])
    if filt:
        k, v = filt.split("=")
        df = df[df[k].isin(v.split(","))]
    fig, axes = plt.subplots(len(metrics), len(TASKS), figsize=(6 * len(TASKS), 3.6 * len(metrics)), squeeze=False)
    keys = sorted(df.groupby(["rep", "obs"]).groups.keys())
    cmap = plt.get_cmap("tab10" if len(keys) <= 10 else "tab20")
    for j, task in enumerate(TASKS):
        for mi, metric in enumerate(metrics):
            ax = axes[mi, j]
            for ci, (rep, obs) in enumerate(keys):
                d = df[(df.task == task) & (df.rep == rep) & (df.obs == obs)]
                if d.empty:
                    continue
                piv = d.pivot_table(index="step", columns="seed", values=metric).sort_index().ffill()
                m, s = piv.mean(axis=1), piv.std(axis=1).fillna(0)
                lab = f"{rep} | {obs} (n={piv.shape[1]})"
                ax.plot(piv.index / 1e6, m, label=lab, color=cmap(ci))
                ax.fill_between(piv.index / 1e6, m - s, m + s, alpha=0.15, color=cmap(ci))
            ax.set_title(f"{task}: {metric}")
            ax.set_xlabel("env steps (M)")
            ax.grid(alpha=0.3)
        axes[0, j].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print("saved", out)


def reps(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for j, task in enumerate(TASKS):
        rows = []
        for f in glob.glob(f"{root}/{task}/metrics_*.json"):
            rows += json.load(open(f))
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        for i, metric in enumerate(["r2", "prior_bestN"]):
            ax = axes[i, j]
            for kind in ["pca", "dct"]:
                d = df[df.kind == kind].sort_values("dim")
                ax.plot(d.dim, d[metric], "k--" if kind == "pca" else "k:", lw=2, label=kind.upper())
            v = df[df.kind == "vae"]
            for ci, cond in enumerate(["none", "hand", "proprio", "std", "priv_approx", "priv"]):
                d = v[v.cond == cond]
                if d.empty:
                    continue
                # best beta per dim (by held-out recon for r2, by prior coverage for prior_bestN)
                best = d.loc[d.groupby("dim")[metric].idxmax() if metric == "r2" else d.groupby("dim")[metric].idxmin()]
                ax.plot(best.dim, best[metric], "o-", color=plt.get_cmap("tab10")(ci), label=f"VAE cond={cond}")
            ax.set_xlabel("latent dim")
            ax.set_title(f"{task}: " + ("held-out reconstruction R² (best β)" if metric == "r2" else
                                         "prior coverage: best-of-256 z~N(0,I) MSE (best β, lower=better)"))
            ax.grid(alpha=0.3)
            if metric == "r2":
                ax.set_ylim(max(0, ax.get_ylim()[0]), 1.0)
            else:
                ax.set_yscale("log")
        axes[0, j].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["curves", "reps"])
    p.add_argument("--runs", default="runs/week1")
    p.add_argument("--reps", default="reps")
    p.add_argument("--filter", default=None, help="e.g. obs=std,priv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.what == "curves":
        curves(a.runs.split(","), a.out, filt=a.filter)
    else:
        reps(a.reps, a.out)
