"""Extend Owen's Week 2 performance/ablation figures to Door and Hammer.

Reads completed artifacts only; does not train or evaluate any policy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from latact.plots import curves, load_runs, reps as plot_reps


TASKS = ["door", "hammer"]
REPS = ["full", "pca8", "dct8", "vae8hand", "vae8obs", "vae8none"]
METRICS = ["eval_success", "eval_return"]


def label(rep):
    return (rep.replace("vae8obs", "vae8\n(cond=obs)")
            .replace("vae8hand", "vae8\n(cond=hand)")
            .replace("vae8none", "vae8\n(cond=none)"))


def save(fig, path, dpi=150):
    fig.savefig(path.with_suffix(".png"), dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def read_data(runs):
    frames = []
    for stage, expected in [("ppo", 72), ("ppo_bc", 72), ("sigma", 32)]:
        root = runs / stage
        files = sorted(root.glob("*/*/*/s*/train.csv"))
        assert len(files) == expected, (stage, len(files))
        for path in files:
            assert path.with_name("DONE").is_file(), path
            assert not path.with_name("FAILED").exists() and not path.with_name("CLAIM").exists(), path
        df = load_runs(str(root))
        df["stage"] = stage
        df["run_rep"] = df.rep
        df["rep"] = df.rep.str.split("_ppo").str[0]
        metadata = []
        for path in files:
            args = json.loads(path.with_name("args.json").read_text())
            metadata.append(dict(task=args["task"], run_rep=path.parts[-4], obs=args["obs_mode"],
                                 seed=path.parts[-2], init_logstd=args["init_logstd"],
                                 bc_init=bool(args.get("bc_checkpoint")), path=str(path)))
        df = df.merge(pd.DataFrame(metadata), on=["task", "run_rep", "obs", "seed"], validate="many_to_one")
        df["seed"] = df.seed.str.removeprefix("s").astype(int)
        assert df.groupby(["task", "run_rep", "obs", "seed"]).step.max().eq(49_938_432).all()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summary_bars(main, out):
    """Same late-three metric as week2_bars; dots are individual seed means."""
    per_seed = (main.sort_values("step").groupby(["task", "rep", "obs", "seed", "stage"])[METRICS]
                .agg(lambda v: v.iloc[-3:].mean()).reset_index())
    assert len(per_seed) == 144
    per_seed.to_csv(out / "summary_last3_per_seed.csv", index=False)
    order = [(stage, rep) for stage in ("ppo", "ppo_bc") for rep in REPS]
    fig, axes = plt.subplots(2, 2, figsize=(21, 9), layout="constrained")
    for j, task in enumerate(TASKS):
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            for k, obs in enumerate(("std", "priv")):
                for x, (stage, rep) in enumerate(order):
                    d = per_seed.query("task == @task and obs == @obs and stage == @stage and rep == @rep")
                    assert len(d) == 3
                    xx = x + (k - .5) * .38
                    ax.bar(xx, d[metric].mean(), .36, alpha=.55,
                           color="tab:blue" if obs == "std" else "tab:red",
                           label=f"{obs} obs" if x == 0 else None)
                    ax.scatter([xx]*len(d), d[metric], color="k", s=10, zorder=3)
            ax.set_xticks(range(len(order)), [label(rep) + ("\n+bc" if stage == "ppo_bc" else "")
                                             for stage, rep in order], fontsize=7)
            ax.axvline(len(REPS)-.5, color="gray", ls=":")
            ax.set_title(f"{task}: final {metric.split('_')[1]} (50M steps; right of dotted = BC init)")
            ax.grid(alpha=.3, axis="y")
            ax.legend(fontsize=8)
            if metric == "eval_success":
                ax.set_ylim(-.025, 1.075)
    fig.suptitle("Owen Week 2 format · bars = mean of last 3 evaluations; dots = seeds (n=3)", fontsize=12)
    save(fig, out / "gpu_extension_summary")


def learning_curves(main, out):
    for obs in ("std", "priv"):
        scratch = main[(main.stage == "ppo") & (main.obs == obs)]
        both = main[main.obs == obs].copy()
        both["rep"] = both.rep + np.where(both.bc_init, "+bc", "")
        for data, stem in [(scratch, f"gpu_extension_curves_{obs}"),
                           (both, "gpu_extension_bc_curves" + ("_priv" if obs == "priv" else ""))]:
            # Use Owen's original renderer unchanged: mean ± sample SD over seeds.
            curves([], str(out / f"{stem}.png"), data=data)
            curves([], str(out / f"{stem}.pdf"), data=data)


def ablation_line(ax, d, color, ls, text):
    assert set(d.seed.unique()) == {0, 1}
    piv = d.pivot(index="step", columns="seed", values="eval_success").sort_index()
    assert piv.notna().all().all(), "Mismatched evaluation grids"
    ax.plot(piv.index / 1e6, piv.mean(axis=1), color=color, ls=ls, lw=2, label=f"{text} (n=2)")
    ax.fill_between(piv.index / 1e6, piv.min(axis=1), piv.max(axis=1), color=color, alpha=.12)


def ablation_panels(axes, task, paired, main):
    for ax, rep in zip(axes[:4], ["full", "pca8", "vae8hand", "vae8obs"]):
        d = paired[(paired.task == task) & (paired.rep == rep)]
        for logstd, bc in [(0, False), (-1, False), (0, True), (-1, True)]:
            v = d[(d.init_logstd == logstd) & (d.bc_init == bc)]
            ablation_line(ax, v, "tab:red" if logstd == 0 else "tab:blue", "-" if bc else "--",
                          f"init σ={'1.0' if logstd == 0 else '0.37'}, {'BC init' if bc else 'no BC'}")
        title = {"full": "Full joint space", "pca8": "PCA-8", "vae8hand": "VAE-8, decoder sees hand",
                 "vae8obs": "VAE-8, decoder sees std obs"}[rep]
        ax.set_title(title)
    ax = axes[4]
    for rep, obs, color, text in [("vae8none", "std", "tab:purple", "VAE-8 sees nothing | std obs"),
                                  ("vae8none", "priv", "tab:green", "VAE-8 sees nothing | priv obs"),
                                  ("vae8obs", "std", "tab:gray", "VAE-8 sees std | std obs"),
                                  ("vae8obs", "priv", "tab:olive", "VAE-8 sees priv | priv obs")]:
        d = main[(main.task == task) & (main.rep == rep) & (main.obs == obs) &
                 (main.stage == "ppo") & main.seed.isin([0, 1])]
        assert d.init_logstd.eq(0).all()
        ablation_line(ax, d, color, "-", text)
    ax.set_title("Unconditional vs obs decoder (σ=1, no BC)")
    for ax in axes:
        ax.set_xlabel("env steps (M)")
        ax.set_xlim(0, 50)
        ax.set_ylim(-.05, 1.05)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel(f"{task} eval success")


def ablations(data, main, out):
    ablated = ["full", "pca8", "vae8hand", "vae8obs"]
    paired = data[(data.obs == "std") & data.seed.isin([0, 1]) & data.rep.isin(ablated)].copy()
    groups = paired.groupby(["task", "rep", "bc_init", "init_logstd"]).seed.nunique()
    assert len(groups) == 32 and groups.eq(2).all()
    paired.to_csv(out / "ablation_evaluations.csv", index=False)
    for task in TASKS:
        fig, axes = plt.subplots(1, 5, figsize=(26, 4.8), sharey=True)
        ablation_panels(axes, task, paired, main)
        fig.suptitle(f"{task}: exploration × BC init · matched seeds 0/1; bands = seed min–max", fontsize=12)
        fig.tight_layout()
        save(fig, out / f"gpu_extension_abl_curves_{task}")
    fig, axes = plt.subplots(2, 5, figsize=(26, 9.5), sharey=True)
    for row, task in enumerate(TASKS):
        ablation_panels(axes[row], task, paired, main)
    fig.suptitle("Exploration × BC init · matched seeds 0/1; bands = seed min–max\n"
                 "Initial σ is learned during PPO; evaluation is deterministic", fontsize=13)
    fig.tight_layout()
    save(fig, out / "gpu_extension_abl_curves")


def simulator_checks(runs, out):
    reports = {task: json.loads((runs / "validation" / f"{task}.json").read_text()) for task in TASKS}
    assert all(v["checks_passed"] for v in reports.values())
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    x = np.arange(2)
    ax = axes[0, 0]
    for offset, platform, color in [(-.2, "cpu", "tab:blue"), (.2, "gpu", "tab:orange")]:
        ax.bar(x+offset, [reports[t]["C_open_loop_replay"][f"{platform}_success"] for t in TASKS], .4,
               label="CPU MuJoCo" if platform == "cpu" else "GPU MJX-Warp", color=color)
    for i, task in enumerate(TASKS):
        d = reports[task]["C_open_loop_replay"]
        ax.text(i, 1.03, f"return {d['cpu_return']:.0f} vs {d['gpu_return']:.0f}\ncorr={d['per_episode_return_corr']:.4f}",
                ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=TASKS, ylim=(0, 1.2), title="Open-loop replay of 25 human demos: success")
    ax.legend(fontsize=9)
    ax = axes[0, 1]
    labels = []
    for task in TASKS:
        for metric, text in [("std_obs_err", "obs"), ("reward_err", "reward")]:
            i = len(labels)
            labels.append(f"{task}\n{text}")
            d = reports[task]["B_one_step"][metric]
            ax.bar(i-.2, max(d["median"], 1e-12), .4, color="tab:green", label="median" if i == 0 else None)
            ax.bar(i+.2, max(d["p99"], 1e-12), .4, color="tab:red", label="99th percentile" if i == 0 else None)
    samples = {v["validation_args"]["n"] for v in reports.values()}
    assert len(samples) == 1
    ax.set(xticks=range(4), xticklabels=labels, yscale="log",
           title=f"One-step |CPU − GPU| from {next(iter(samples))} identical demo states/actions")
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    for i, task in enumerate(TASKS):
        d = reports[task]["D_random_rollouts"]
        for offset, platform, color in [(-.1, "cpu", "tab:blue"), (.1, "gpu", "tab:orange")]:
            ax.errorbar(i+offset, d[f"{platform}_return_mean"], d[f"{platform}_return_std"],
                        fmt="o", color=color, label=platform.upper() if i == 0 else None)
    episodes = {v["validation_args"]["rollouts"] for v in reports.values()}
    assert len(episodes) == 1
    ax.set(xticks=x, xticklabels=TASKS, yscale="symlog",
           title=f"Random-action rollouts ({next(iter(episodes))} episodes): return mean ± SD")
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    selected = [("door_full_bc", "door", "ppo_bc", "full", "std"),
                ("hammer_full_bc", "hammer", "ppo_bc", "full", "std"),
                ("door_vae_obs", "door", "ppo", "vae8obs", "std"),
                ("hammer_vae_obs_priv", "hammer", "ppo", "vae8obs", "priv")]
    rows = []
    for name, task, stage, rep, obs in selected:
        cpu = json.loads((runs / "cpu_spotcheck_1240" / f"{name}.json").read_text())
        train = pd.read_csv(runs / stage / task / rep / obs / "s0/train.csv")
        gpu = train.loc[(train.eval_success + 1e-6*train.eval_return).idxmax()]
        rows.append(dict(task=task, stage=stage, rep=rep, obs=obs, seed=0, gpu_return=gpu.eval_return,
                         cpu_return=cpu["cpu_return"], gpu_success=gpu.eval_success, cpu_success=cpu["cpu_success"]))
        ax.scatter(gpu.eval_return, cpu["cpu_return"], color="tab:purple" if task == "door" else "tab:brown")
        ax.annotate(f"{task} {rep}{'+bc' if stage == 'ppo_bc' else ''}",
                    (gpu.eval_return, cpu["cpu_return"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    transfer = pd.DataFrame(rows)
    transfer.to_csv(out / "gpu_cpu_selected_checkpoints.csv", index=False)
    bounds = [min(0, transfer[["gpu_return", "cpu_return"]].min().min()),
              1.15*transfer[["gpu_return", "cpu_return"]].max().max()]
    ax.plot(bounds, bounds, "k--", lw=1)
    ax.set(xlabel="GPU return of selected best checkpoint", ylabel="Same checkpoint on CPU MuJoCo",
           title="GPU → CPU spot checks: 4 selected policies, 50 CPU episodes each")
    ax.grid(alpha=.3)
    fig.suptitle("Door/Hammer simulator validation · existing recorded checks", fontsize=13)
    save(fig, out / "gpu_vs_cpu")


def traversals(rep_root, out):
    # Use software rendering; no training GPU is needed or initialized.
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from latact.viz import traverse
    for task in TASKS:
        root = rep_root / task / "extension_v1"
        stem = out / f"traverse_{task}"
        traverse(task, [str(root / name) for name in
                       ("pca_k8.pt", "vae_hand_z8_b0.001.pt", "vae_std_z8_b0.001.pt")],
                 f"data/{task}_human.npz", str(stem.with_suffix(".png")))
        plt.gcf().savefig(stem.with_suffix(".pdf"))
        plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs_gpu/extension_v1"))
    parser.add_argument("--out", type=Path, default=Path("media/extension_v1"))
    parser.add_argument("--reps", type=Path, default=Path("reps"))
    parser.add_argument("--skip-traversals", action="store_true", help="Skip CPU-rendered latent traversal images")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = read_data(args.runs)
    data.to_csv(args.out / "evaluations.csv", index=False)
    main_data = data[data.stage.isin(["ppo", "ppo_bc"])].copy()
    summary_bars(main_data, args.out)
    learning_curves(main_data, args.out)
    ablations(data, main_data, args.out)
    for suffix in ("png", "pdf"):
        plot_reps(str(args.reps), str(args.out / f"rep_metrics.{suffix}"), tasks=TASKS, subdir="extension_v1")
    simulator_checks(args.runs, args.out)
    if not args.skip_traversals:
        traversals(args.reps, args.out)
    metadata = dict(
        reference="latact/plots.py: curves, week2_bars, abl_curves, reps",
        tasks=TASKS, main_runs=144, sigma_extra_runs=32,
        summary="Per-seed mean of last 3 recorded evals, then mean across seeds; black dots are seeds (n=3).",
        curves="Mean ± sample standard deviation (n=3); no smoothing or interpolation.",
        ablation="Matched seeds 0/1 for both sigma values and both BC branches; mean with seed min–max bands.",
        decoder_comparison="Unconditional versus observation-conditioned scratch PPO at initial sigma=1, matched seeds 0/1.",
        representation_metrics="Existing held-out metrics at latent dimension 8 and beta 0.001 only; no latent-dimension sweep.",
        simulator_validation="Existing 128-state/25-demo/8-random-episode checks and four selected best-checkpoint CPU spot checks; no CPU-PPO training-curve comparison is available for these tasks.",
        traversals="Owen's traversal renderer: PCA/hand-conditioned VAE/std-conditioned VAE, first four latent coordinates, encoded demo action plus offsets -2..2, fixed decoder condition; software-rendered on CPU.",
        extension_differences="All six representations and both observations have three-seed BC→PPO results; the original BC pilot was smaller. This extension uses a 20/5 demo split.",
        default_initial_sigma="Full actions: exp(-1); latent actions: 1.0. Sigma is learned during PPO. Evaluation is deterministic.",
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.out.iterdir())
               if p.suffix in (".png", ".pdf", ".csv")})
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with zipfile.ZipFile(args.out / "owen_style_door_hammer.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in [*metadata["files"], "manifest.json"]:
            bundle.write(args.out / name, arcname=name)
    print(f"Saved {len(metadata['files'])} figures/data files to {args.out}")


if __name__ == "__main__":
    main()
