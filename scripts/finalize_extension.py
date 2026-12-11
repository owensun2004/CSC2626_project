"""Validate the completed extension sweep and summarize main/sigma results.

Run from the repository root after syncing completed Fir outputs. No training or
GPU initialization is performed. Pickles must be trusted experiment artifacts.
"""
import hashlib
import json
import pickle
import shlex
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summarize_experiments import main as summarize


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_gpu/extension_v1"
OUT = RUNS / "summary"
REPS = ["full", "pca8", "dct8", "vae8none", "vae8hand", "vae8obs"]
LABELS = ["Full", "PCA", "DCT", "VAE-none", "VAE-hand", "VAE-obs"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_arrays(value):
    if isinstance(value, dict):
        return sum(finite_arrays(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(finite_arrays(v) for v in value)
    if isinstance(value, np.ndarray):
        assert np.isfinite(value).all(), "Nonfinite model array"
        return 1
    return 0


def options(command):
    words = shlex.split(command)
    result = {}
    i = 0
    while i < len(words):
        if words[i].startswith("--"):
            key = words[i][2:]
            if i + 1 < len(words) and not words[i + 1].startswith("--"):
                result[key] = words[i + 1]
                i += 1
            else:
                result[key] = True
        i += 1
    return result


def validate():
    manifest = json.loads((ROOT / "experiments/extension_v1/hybrid/manifest.json").read_text())
    canonical = []
    for stage in ("bc", "ppo", "ppo_bc", "sigma"):
        source = ROOT / f"experiments/extension_v1/{stage}.txt"
        assert sha(source) == manifest["source_hashes"][stage], stage
        canonical += [(stage, c) for c in source.read_text().splitlines()
                      if c.strip() and not c.lstrip().startswith("#")]
    assigned = [c for site in ("local", "fir") for name in ("bc", "ppo_all")
                for c in (ROOT / f"experiments/extension_v1/hybrid/{site}/{name}.txt").read_text().splitlines()
                if c.strip()]
    assert Counter(assigned) == Counter(c for _, c in canonical)
    assert len(canonical) == len(set(options(c)["out"] for _, c in canonical)) == 248
    hashes, checkpoints, counts = {}, 0, Counter()
    simulator = {p.name: sha(p) for p in (ROOT / "latact").glob("*.py")
                 if p.name in ("envs.py", "mjx_env.py", "demos.py")}
    for stage, command in canonical:
        opts = options(command)
        folder = ROOT / opts["out"]
        assert (folder / "DONE").is_file(), folder
        assert not (folder / "FAILED").exists() and not (folder / "CLAIM").exists(), folder
        args = json.loads((folder / "args.json").read_text())
        for key, expected in opts.items():
            actual = args[key]
            if isinstance(actual, bool):
                assert actual is expected, (folder, key)
            elif isinstance(actual, (float, int)):
                assert float(expected) == actual, (folder, key)
            else:
                assert expected == actual, (folder, key)
        assert args["reward_version"] == "dapg_dense_v1"
        assert args["simulator_source_hashes"] == simulator
        initial = json.loads((folder / "initial_eval.json").read_text())
        assert 0 <= initial["eval_success"] <= 1
        if stage == "bc":
            metrics = json.loads((folder / "bc_metrics.json").read_text())
            train, val = set(metrics["train_episodes"]), set(metrics["val_episodes"])
            assert len(train) == 20 and val == {0, 3, 12, 15, 21} and train.isdisjoint(val)
            models = [folder / "bc.pkl"]
        else:
            df = pd.read_csv(folder / "train.csv")
            expected = (args["total_steps"] // (args["num_envs"] * args["unroll"])) * args["num_envs"] * args["unroll"]
            assert int(df.step.iloc[-1]) == expected == 49_938_432, folder
            assert len(df) == 11 and int(df["update"].iloc[-1]) == 380, folder
            assert (df.step.diff().dropna() > 0).all(), folder
            assert (df.step == 131072 * (df["update"] + 1)).all(), folder
            assert not np.isinf(df.select_dtypes(include=np.number).to_numpy()).any(), folder
            assert np.isfinite(df[["pg_loss", "v_loss", "std", "approx_kl"]]).all().all(), folder
            assert df.eval_success.dropna().between(0, 1).all() and pd.notna(df.eval_success.iloc[-1]), folder
            models = [folder / "best.pkl", folder / "last.pkl"]
        for path in models:
            with path.open("rb") as handle:
                ckpt = pickle.load(handle)
            assert finite_arrays(ckpt["params"]) > 0, path
            assert finite_arrays(ckpt["obs_rms"]) > 0, path
            checkpoints += 1
        for name in ("args.json", "DONE", "train.csv", "initial_eval.json", "bc_metrics.json", "runner.json", "best.pkl", "last.pkl", "bc.pkl"):
            path = folder / name
            if path.exists():
                hashes[str(path.relative_to(ROOT))] = sha(path)
        counts[stage] += 1
    assert checkpoints == 424
    proof = json.loads((RUNS / "monitor/final-fir-proof.json").read_text())
    assert proof["all_done"] and proof["active_claims"] == proof["unresolved_failed_outputs"] == 0
    for group in ("representation_hashes", "data_hashes"):
        for name, digest in proof[group].items():
            assert sha(ROOT / name) == digest, name
    transfer = json.loads((RUNS / "monitor/completed-artifacts-final-sha256.json").read_text())
    for name, digest in transfer.items():
        assert sha(ROOT / name) == digest, name
    (OUT / "artifact_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), all_done=True,
                  counts=dict(counts), checkpoints_finite=checkpoints, ppo_final_steps=49_938_432,
                  command_settings_match=True, source_hashes_match=True, disjoint_ownership=True,
                  data_and_representation_hashes_match=True, shared_demo_split_verified=True,
                  active_claims=0, unresolved_failed_outputs=0, finished_utc=proof["finished_utc"])
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def group(df, keys):
    return df.groupby(keys, as_index=False).agg(
        seeds=("seed", "count"), mean_final_success=("final_success", "mean"),
        sd_final_success=("final_success", "std"), mean_late_success=("late_success", "mean"),
        sd_late_success=("late_success", "std"))


def plots(main, sigma):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True, layout="constrained")
    for row, task in enumerate(("door", "hammer")):
        for col, obs in enumerate(("std", "priv")):
            ax = axes[row, col]
            for offset, stage, label in ((-.18, "ppo", "PPO"), (.18, "ppo_bc", "BC → PPO")):
                d = main.query("task == @task and obs == @obs and stage == @stage").set_index("rep").loc[REPS]
                ax.bar(np.arange(6) + offset, 100*d.mean_final_success, .36,
                       yerr=100*d.sd_final_success, capsize=3, label=label)
            ax.set(title=f"{task.title()} · {obs}", xticks=range(6), xticklabels=LABELS, ylim=(0, 105))
            ax.tick_params(axis="x", rotation=20)
            ax.grid(axis="y", alpha=.2)
            if col == 0:
                ax.set_ylabel("Final success (%)")
    axes[0, 0].legend()
    fig.suptitle("Main study: final evaluation mean ± sample SD, 3 seeds\n50M requested steps per run (49.94M executed)")
    fig.savefig(OUT / "main_study.png", dpi=180)
    plt.close(fig)
    reps = ["full", "pca8", "vae8hand", "vae8obs"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    for row, task in enumerate(("door", "hammer")):
        for col, branch in enumerate(("ppo", "ppo_bc")):
            ax = axes[row, col]
            for offset, init, label in ((-.18, -1, "Initial σ = 0.368"), (.18, 0, "Initial σ = 1.0")):
                d = sigma.query("task == @task and branch == @branch and init_logstd == @init").set_index("rep").loc[reps]
                ax.bar(np.arange(4) + offset, 100*d.mean_final_success, .36,
                       yerr=100*d.sd_final_success, capsize=3, label=label)
            ax.set(title=f"{task.title()} · {'PPO' if branch == 'ppo' else 'BC → PPO'}",
                   xticks=range(4), xticklabels=["Full", "PCA", "VAE-hand", "VAE-obs"], ylim=(0, 105))
            ax.grid(axis="y", alpha=.2)
            if col == 0:
                ax.set_ylabel("Final success (%)")
    axes[0, 0].legend()
    fig.suptitle("Initial exploration σ: matched seeds 0 and 1, std observations\nMean ± sample SD; σ is learned during PPO; evaluation is deterministic")
    fig.savefig(OUT / "sigma_ablation.png", dpi=180)
    plt.close(fig)


def main():
    summarize()
    report = validate()
    d = pd.read_csv(OUT / "per_seed.csv")
    assert len(d) == 248 and d.complete.all()
    main_table = group(d[d.stage.isin(["ppo", "ppo_bc"])], ["task", "obs", "rep", "stage"])
    assert len(main_table) == 48 and (main_table.seeds == 3).all()
    main_table.to_csv(OUT / "main_study.csv", index=False)
    group(d[d.stage == "bc"], ["task", "obs", "rep"]).to_csv(OUT / "bc_only.csv", index=False)
    paired = d[(d.stage.isin(["ppo", "ppo_bc"]) & (d.obs == "std") & d.seed.isin([0, 1]) &
                d.rep.isin(["full", "pca8", "vae8hand", "vae8obs"])) | (d.stage == "sigma")].copy()
    paired["branch"] = paired.apply(lambda r: ("ppo_bc" if "_ppo_bc_" in r.rep else "ppo")
                                     if r.stage == "sigma" else r.stage, axis=1)
    paired["rep"] = paired.rep.str.split("_ppo").str[0]
    paired["init_logstd"] = np.rint(np.log(paired.init_sigma)).astype(int)
    assert len(paired) == 64 and not paired.duplicated(["task", "rep", "branch", "seed", "init_logstd"]).any()
    paired.to_csv(OUT / "sigma_paired_per_seed.csv", index=False)
    sigma = group(paired, ["task", "rep", "branch", "init_logstd"])
    assert len(sigma) == 32 and (sigma.seeds == 2).all()
    sigma.to_csv(OUT / "sigma_summary.csv", index=False)
    delta = paired.pivot(index=["task", "rep", "branch", "seed"], columns="init_logstd", values="final_success")
    delta["delta_sigma1_minus_sigma0368"] = delta[0] - delta[-1]
    delta.to_csv(OUT / "sigma_paired_deltas.csv")
    plots(main_table, sigma)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
