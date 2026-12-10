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
        try:
            df = pd.read_csv(f)
        except (pd.errors.EmptyDataError, FileNotFoundError):
            continue  # A running trainer may not have written its first eval yet.
        if "eval_success" not in df:
            continue
        df = df[df.eval_success.notna()]
        df = df.assign(task=task, rep=rep, obs=obs, seed=seed)
        rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def curves(roots, out, group="obs", metrics=("eval_success", "eval_return"), filt=None, data=None):
    df = pd.concat([load_runs(r) for r in roots]) if data is None else data.copy()
    if filt:
        k, v = filt.split("=")
        df = df[df[k].isin(v.split(","))]
    tasks = [t for t in [*TASKS, "door", "hammer"] if t in set(df.task)]
    if not tasks:
        raise ValueError("no evaluated runs match the requested roots/filter")
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(6 * len(tasks), 3.6 * len(metrics)), squeeze=False)
    keys = sorted(df.groupby(["rep", "obs"]).groups.keys())
    cmap = plt.get_cmap("tab10" if len(keys) <= 10 else "tab20")
    for j, task in enumerate(tasks):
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
        axes[0, j].legend(fontsize=7, ncol=2 if len(keys) > 8 else 1)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


def reps(root, out, tasks=None, subdir=""):
    tasks = TASKS if tasks is None else tasks
    fig, axes = plt.subplots(2, len(tasks), figsize=(6.5 * len(tasks), 8), squeeze=False)
    dimensions = set()
    for j, task in enumerate(tasks):
        rows = []
        for f in glob.glob(os.path.join(root, task, subdir, "metrics_*.json")):
            rows += json.load(open(f))
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        dimensions.update(df.dim.unique())
        for i, metric in enumerate(["r2", "prior_bestN"]):
            ax = axes[i, j]
            for kind in ["pca", "dct"]:
                d = df[df.kind == kind].sort_values("dim")
                ax.plot(d.dim, d[metric], "k--" if kind == "pca" else "k:", lw=2,
                        marker="o" if len(d) == 1 else None, label=kind.upper())
            v = df[df.kind == "vae"]
            for ci, cond in enumerate(["none", "hand", "proprio", "std", "priv_approx", "priv"]):
                d = v[v.cond == cond]
                if d.empty:
                    continue
                # best beta per dim (by held-out recon for r2, by prior coverage for prior_bestN)
                best = d.loc[d.groupby("dim")[metric].idxmax() if metric == "r2" else d.groupby("dim")[metric].idxmin()]
                ax.plot(best.dim, best[metric], "o-", color=plt.get_cmap("tab10")(ci), label=f"VAE cond={cond}")
            ax.set_xlabel("latent dim")
            if df.dim.nunique() == 1:
                ax.set_xticks(sorted(df.dim.unique()))
            ax.set_title(f"{task}: " + ("held-out reconstruction R² (best β)" if metric == "r2" else
                                         "prior coverage (lower=better)\nbest-of-256 z~N(0,I) MSE (best β)"))
            ax.grid(alpha=0.3)
            if metric == "r2":
                ax.set_ylim(max(0, ax.get_ylim()[0]), 1.0)
            else:
                ax.set_yscale("log")
        axes[0, j].legend(fontsize=7)
    if len(dimensions) == 1:
        fig.suptitle(f"Available representations: latent dimension {next(iter(dimensions))} (no dimension sweep)")
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)



def gpu_vs_cpu(out, cpu_root="runs/week1", gpu_root="runs_gpu/week1"):
    import json as _json

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    # (0,0) demo replay + random rollouts
    V = {t: _json.load(open(f"media/validate_{t}.json")) for t in TASKS}
    a = ax[0, 0]
    x = np.arange(2)
    for k, (lab, key_c, key_g) in enumerate([("CPU", "cpu_success", "gpu_success")]):
        a.bar(x - 0.2, [V[t]["C_open_loop_replay"]["cpu_success"] for t in TASKS], 0.4, label="CPU MuJoCo", color="tab:blue")
        a.bar(x + 0.2, [V[t]["C_open_loop_replay"]["gpu_success"] for t in TASKS], 0.4, label="GPU MJX-Warp", color="tab:orange")
    for i, t in enumerate(TASKS):
        c = V[t]["C_open_loop_replay"]
        a.text(i, 1.03, f"return {c['cpu_return']:.0f} vs {c['gpu_return']:.0f}\ncorr={c['per_episode_return_corr']:.4f}", ha="center", fontsize=8)
    a.set_xticks(x, TASKS)
    a.set_ylim(0, 1.2)
    a.set_title("open-loop replay of 25 human demos: success")
    a.legend(fontsize=8, loc="lower right")
    # (0,1) one-step errors
    a = ax[0, 1]
    rows = []
    for t in TASKS:
        b = V[t]["B_one_step"]
        rows += [(f"{t}\nobs", b["std_obs_err"]), (f"{t}\nreward", b["reward_err"])]
    for i, (lab, s) in enumerate(rows):
        a.bar(i - 0.2, s["median"] + 1e-9, 0.4, color="tab:green", label="median" if i == 0 else None)
        a.bar(i + 0.2, s["p99"], 0.4, color="tab:red", label="99th pct" if i == 0 else None)
    a.set_yscale("log")
    a.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    a.set_title("one-step |CPU - GPU| from 512 identical demo states+actions")
    a.legend(fontsize=8)
    # (0,2) random rollouts
    a = ax[0, 2]
    for i, t in enumerate(TASKS):
        d = V[t]["D_random_rollouts"]
        a.errorbar(i - 0.1, d["cpu_return_mean"], d["cpu_return_std"], fmt="o", color="tab:blue", label="CPU" if i == 0 else None)
        a.errorbar(i + 0.1, d["gpu_return_mean"], d["gpu_return_std"], fmt="o", color="tab:orange", label="GPU" if i == 0 else None)
    a.set_xticks(range(2), TASKS)
    a.set_yscale("symlog")
    a.set_title("random-action rollouts (64 eps): return mean ± std")
    a.legend(fontsize=8)
    # (1,0) transfer scatter
    a = ax[1, 0]
    for f in glob.glob(f"{gpu_root}/**/cpu_eval.json", recursive=True):
        ce = _json.load(open(f))
        df = pd.read_csv(os.path.join(os.path.dirname(f), "train.csv"))
        if "eval_success" not in df:
            continue
        df = df[df.eval_success.notna()]
        best = df.loc[(df.eval_success + 1e-6 * df.eval_return).idxmax()]
        task = "relocate" if "/relocate/" in f else "pen"
        a.scatter(best.eval_return, ce["cpu_return"], color="tab:purple" if task == "pen" else "tab:brown", s=25,
                  label=task if task not in [h.get_label() for h in a.collections[:-1]] else None)
    a.plot([-100, 12000], [-100, 12000], "k--", lw=1)
    a.set_xscale("symlog")
    a.set_yscale("symlog")
    a.set_xlabel("return of GPU-trained policy, evaluated on GPU")
    a.set_ylabel("same policy evaluated on CPU MuJoCo")
    a.set_title("policy transfer GPU→CPU (23 week-1 policies)")
    a.legend(fontsize=8)
    # (1,1)/(1,2) pen std full: CPU vs GPU learning curves
    for j, xaxis in enumerate(["step", "minutes"]):
        a = ax[1, 1 + j]
        for root, lab, col in [(cpu_root, "CPU PPO (16 envs, 256x2 MLP)", "tab:blue"), (gpu_root, "GPU PPO (4096 envs, 512-256-128)", "tab:orange")]:
            for k, f in enumerate(glob.glob(f"{root}/pen/full/std/s*/train.csv")):
                df = pd.read_csv(f)
                df = df[df.eval_success.notna()]
                xs = df.step / 1e6 if xaxis == "step" else df.step / df.sps.ffill() / 60
                a.plot(xs, df.eval_success, color=col, alpha=0.8, label=lab if k == 0 else None)
        a.set_xlabel("env steps (M)" if xaxis == "step" else "wall-clock minutes")
        if xaxis == "minutes":
            a.set_xscale("log")
        a.set_ylabel("eval success")
        a.set_title(f"pen, full actions, std obs: success vs {'env steps' if xaxis == 'step' else 'wall-clock'}")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=105)
    print("saved", out)


def week2_bars(out, roots=("runs_gpu/week1", "runs_gpu/week2", "runs_gpu/week2_bc")):
    """final-phase eval success (mean of last 3 evals) per action rep, obs in {std, priv}; dots = seeds"""
    df = pd.concat([load_runs(r) for r in roots])
    df = df[df.obs.isin(["std", "priv"])]
    reps_order = ["full", "pca8", "dct8", "vae8hand", "vae8obs", "full+bc", "pca8+bc", "vae8hand+bc"]
    df["rep2"] = df.rep.where(~df.rep.isin(["vae8std", "vae8priv"]), "vae8obs")
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    cols = {"std": "tab:blue", "priv": "tab:red"}
    for j, task in enumerate(TASKS):
        for i, metric in enumerate(["eval_success", "eval_return"]):
            ax = axes[i, j]
            for k, obs in enumerate(["std", "priv"]):
                for x, rep in enumerate(reps_order):
                    d = df[(df.task == task) & (df.obs == obs) & (df.rep2 == rep)]
                    if d.empty:
                        continue
                    fin = d.sort_values("step").groupby("seed")[metric].apply(lambda v: v.iloc[-3:].mean())
                    xx = x + (k - 0.5) * 0.38
                    ax.bar(xx, fin.mean(), 0.36, color=cols[obs], alpha=0.55, label=f"{obs} obs" if x == 0 else None)
                    ax.scatter([xx] * len(fin), fin.values, color="k", s=10, zorder=3)
            ax.set_xticks(range(len(reps_order)), [r.replace("vae8obs", "vae8\n(cond=obs)").replace("vae8hand", "vae8\n(cond=hand)") for r in reps_order], fontsize=8)
            ax.axvline(4.5, color="gray", ls=":")
            ax.set_title(f"{task}: final {metric.split('_')[1]} (50M steps; right of dotted = BC-init pilot)")
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print("saved", out)


def abl_curves(out):
    """relocate, std obs: exploration noise x BC init, per action space; plus the unconditional-decoder VAE."""
    R = "runs_gpu/{}/relocate/{}/{}/s*/train.csv"
    panels = [
        ("Full joint space (30-D)", [("week1", "full", "std", 1, 0), ("week2_abl", "full_ls-1", "std", 0, 0),
                                     ("week2_abl", "full+bc_ls0", "std", 1, 1), ("week2_bc", "full+bc", "std", 0, 1)]),
        ("PCA-8", [("week2", "pca8", "std", 1, 0), ("week2_abl", "pca8_ls-1", "std", 0, 0),
                   ("week2_abl", "pca8+bc_ls0", "std", 1, 1), ("week2_bc", "pca8+bc", "std", 0, 1)]),
        ("VAE-8, decoder sees std obs", [("week2", "vae8std", "std", 1, 0), ("week2_abl", "vae8std_ls-1", "std", 0, 0),
                                         ("week2_abl", "vae8std+bc_ls-1", "std", 0, 1)]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6), sharey=True)
    for ax, (title, runs) in zip(axes, panels):
        for root, rep, obs, hi, bc in runs:
            _line(ax, glob.glob(R.format(root, rep, obs)), ("tab:red" if hi else "tab:blue"), "-" if bc else "--",
                  f"init σ={'1.0' if hi else '0.37'}, {'BC init' if bc else 'no BC'}")
        ax.set_title(title)
    ax = axes[3]
    for root, rep, obs, c, lab in [("week2", "vae8none", "std", "tab:purple", "VAE-8 sees nothing | std obs"),
                                   ("week2", "vae8none", "priv", "tab:green", "VAE-8 sees nothing | priv obs"),
                                   ("week2", "vae8std", "std", "tab:gray", "VAE-8 sees std | std obs"),
                                   ("week2", "vae8priv", "priv", "tab:olive", "VAE-8 sees priv | priv obs")]:
        _line(ax, glob.glob(R.format(root, rep, obs)), c, "-", lab)
    ax.set_title("Decoder that can't act as a policy (σ=1.0, no BC)")
    for ax in axes:
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("relocate eval success")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    print("saved", out)


def _line(ax, files, color, ls, label):
    dfs = []
    for i, f in enumerate(files):
        d = pd.read_csv(f)
        d = d[d.eval_success.notna()]
        dfs.append(d.set_index("step").eval_success.rename(i))
    if not dfs:
        return
    piv = pd.concat(dfs, axis=1).sort_index().ffill()
    m = piv.mean(axis=1)
    ax.plot(piv.index / 1e6, m, color=color, ls=ls, lw=2, label=f"{label} (n={piv.shape[1]})")
    ax.fill_between(piv.index / 1e6, piv.min(axis=1), piv.max(axis=1), color=color, alpha=0.12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["curves", "reps", "gpucpu", "week2", "abl"])
    p.add_argument("--runs", default="runs/week1")
    p.add_argument("--reps", default="reps")
    p.add_argument("--filter", default=None, help="e.g. obs=std,priv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.what == "curves":
        curves(a.runs.split(","), a.out, filt=a.filter)
    elif a.what == "reps":
        reps(a.reps, a.out)
    elif a.what == "abl":
        abl_curves(a.out)
    elif a.what == "week2":
        week2_bars(a.out)
    else:
        gpu_vs_cpu(a.out)

