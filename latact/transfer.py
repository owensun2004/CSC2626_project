"""Pen transfer pilot: source-only VAE fitting, target reconstruction, and PPO.

python -m latact.transfer prepare
python -m latact.transfer train --label src_door --out reps/transfer_pen_v1/src_door
python -m latact.transfer evaluate
python -m latact.transfer summarize
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shlex

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = ["relocate", "pen", "door", "hammer"]
DEFAULT_PLAN = Path("experiments/transfer_pen_v1")
DEFAULTS = dict(group="transfer_pen_v1", target="pen", sources=["relocate", "door", "hammer"],
                conditioning="none", latent_dim=8, beta=.001, vae_steps=20000, hidden=256, layers=3,
                representation_seed=0, split_seed=0, sampling_seed=0, val_episodes=5,
                train_examples=4000, validation_examples=1000, prior_samples=256,
                rl_seeds=[0, 1, 2], total_steps=50000000, num_envs=4096, unroll=32,
                eval_every=1000000,
                obs_mode="std", latent_init_logstd=0., full_init_logstd=-1., cpu_jobs=2, gpu_jobs=2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2) + "\n"
    if immutable and path.exists():
        assert path.read_text() == text, f"Existing plan differs; use a new experiment group: {path}"
    else:
        path.write_text(text)


def write_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path) as old:
            assert set(old.files) == set(arrays) and all(np.array_equal(old[k], v) for k, v in arrays.items()), path
    else:
        np.savez_compressed(path, **arrays)


def actuator_mapping():
    import mujoco
    from latact.envs import make_env
    reports = {}
    for task in TASKS:
        env = make_env(task)
        try:
            m = env.unwrapped.model
            reports[task] = dict(names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)],
                                 ctrlrange=m.actuator_ctrlrange.tolist(), gear=m.actuator_gear.tolist())
        finally:
            env.close()
    canonical = reports["pen"]["names"]
    assert len(canonical) == 24 and len(set(canonical)) == 24
    mapping = {}
    for task, report in reports.items():
        indices = [report["names"].index(name) for name in canonical]
        np.testing.assert_allclose(np.asarray(report["ctrlrange"])[indices], reports["pen"]["ctrlrange"])
        np.testing.assert_allclose(np.asarray(report["gear"])[indices], reports["pen"]["gear"])
        mapping[task] = dict(indices=indices, native_dim=len(report["names"]))
    return dict(canonical_actuators=canonical, tasks=mapping,
                normalized_control_ranges_match=True, actuator_gears_match=True)


def conditions(cfg):
    assert cfg["target"] == "pen" and cfg["conditioning"] == "none"
    assert cfg["latent_dim"] == 8 and cfg["beta"] == .001
    assert len(cfg["sources"]) == len(set(cfg["sources"])) == 3 and "pen" not in cfg["sources"]
    result = {"src_" + "_".join(s): list(s) for n in (1, 2, 3) for s in itertools.combinations(cfg["sources"], n)}
    result["target_pen"] = ["pen"]
    return result


def sampled_pool(root, source_tasks, split, count, cfg, mapping):
    """Equal per-task sampling without replacement; provenance is (task, row, episode)."""
    actions, provenance, episodes = [], [], {}
    for position, task in enumerate(source_tasks):
        with np.load(root / "data" / f"{task}_human.npz") as data:
            eps = np.unique(data["episode"])
            assert len(eps) > cfg["val_episodes"]
            held = np.random.RandomState(cfg["split_seed"]).permutation(eps)[-cfg["val_episodes"]:]
            mask = np.isin(data["episode"], held)
            rows = np.flatnonzero(mask if split == "val" else ~mask)
            n = count // len(source_tasks) + (position < count % len(source_tasks))
            assert n <= len(rows), f"Not enough {split} examples from {task}"
            rng = np.random.RandomState(cfg["sampling_seed"] + 997*TASKS.index(task) + (10000 if split == "val" else 0))
            selected = rows[rng.permutation(len(rows))[:n]]
            a = data["actions"][selected][:, mapping["tasks"][task]["indices"]]
            assert a.shape == (n, 24) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1.00001
            actions.append(a)
            provenance.append(np.column_stack([np.full(n, TASKS.index(task)), selected, data["episode"][selected]]))
            episodes[task] = dict(available_episodes=np.unique(data["episode"][rows]).tolist(),
                                  selected_episodes=np.unique(data["episode"][selected]).tolist(), examples=n)
    return np.concatenate(actions).astype(np.float32), np.concatenate(provenance).astype(np.int64), episodes


def prepare(plan=DEFAULT_PLAN, root=ROOT, cfg=None):
    root, plan = Path(root), Path(root) / plan
    cfg = dict(DEFAULTS if cfg is None else cfg)
    mapping = actuator_mapping()
    variants = conditions(cfg)
    write_json(plan / "config.json", cfg, immutable=True)
    write_json(plan / "actuator_mapping.json", mapping, immutable=True)
    demo_hashes = {t: sha(root / "data" / f"{t}_human.npz") for t in TASKS}
    spec_paths, rep_commands = {}, []
    for label, sources in variants.items():
        train, train_ids, train_eps = sampled_pool(root, sources, "train", cfg["train_examples"], cfg, mapping)
        val, val_ids, val_eps = sampled_pool(root, sources, "val", cfg["validation_examples"], cfg, mapping)
        for task in sources:
            assert set(train_eps[task]["available_episodes"]).isdisjoint(val_eps[task]["available_episodes"])
        if label.startswith("src_"):
            assert all(TASKS[int(i)] != "pen" for i in np.r_[train_ids[:, 0], val_ids[:, 0]])
        dataset = Path("data") / cfg["group"] / f"{label}.npz"
        write_arrays(root / dataset, train_actions=train, val_actions=val, train_provenance=train_ids, val_provenance=val_ids)
        out = Path("reps") / cfg["group"] / label
        spec = dict(label=label, target="pen", sources=sources, target_trained_control=label == "target_pen",
                    dataset=str(dataset), dataset_sha256=sha(root / dataset), out=str(out),
                    source_demo_sha256={t: demo_hashes[t] for t in sources},
                    train=train_eps, validation=val_eps, canonical_actuators=mapping["canonical_actuators"])
        write_json(plan / "specs" / f"{label}.json", spec, immutable=True)
        spec_paths[label] = str((plan / "specs" / f"{label}.json").relative_to(root))
        rep_commands.append(shlex.join(["python", "-m", "latact.transfer", "train", "--plan", str(plan.relative_to(root)),
                                        "--label", label, "--out", str(out)]))
    # Target test data is separate from every source-only model's training/validation file.
    with np.load(root / "data/pen_human.npz") as data:
        held = np.random.RandomState(cfg["split_seed"]).permutation(np.unique(data["episode"]))[-cfg["val_episodes"]:]
        mask = np.isin(data["episode"], held)
        target_path = Path("data") / cfg["group"] / "target_test.npz"
        write_arrays(root / target_path, actions=data["actions"][mask], episode=data["episode"][mask])
    ppo_commands = []
    labels = ["full", "target_pen", *[label for label in variants if label != "target_pen"]]
    for seed, label in itertools.product(cfg["rl_seeds"], labels):
        rep = "full" if label == "full" else str(Path("reps") / cfg["group"] / label / "vae_none_z8_b0.001.pt")
        ppo_commands.append(shlex.join(["python", "-m", "latact.ppo_jax", "--task", "pen", "--obs_mode", cfg["obs_mode"],
                                        "--rep", rep, "--seed", str(seed), "--total_steps", str(cfg["total_steps"]),
                                        "--num_envs", str(cfg["num_envs"]), "--unroll", str(cfg["unroll"]),
                                        "--epochs", "4", "--minibatches", "32", "--hidden", "512,256,128",
                                        "--eval_every", str(cfg["eval_every"]),
                                        "--eval_initial", "--init_logstd", str(cfg["full_init_logstd"] if label == "full" else cfg["latent_init_logstd"]),
                                        "--out", f"runs_gpu/{cfg['group']}/ppo/pen/{label}/{cfg['obs_mode']}/s{seed}"]))
    for name, lines in [("reps", rep_commands), ("ppo", ppo_commands)]:
        path = plan / f"{name}.txt"
        text = "\n".join(lines) + "\n"
        assert not path.exists() or path.read_text() == text, path
        path.write_text(text)
    manifest = dict(group=cfg["group"], target="pen", transfer_conditions=7, representation_models=8,
                    ppo_runs=len(ppo_commands), specs=spec_paths, target_test=str(target_path),
                    target_test_sha256=sha(root / target_path), original_demo_sha256=demo_hashes,
                    representation_seed=cfg["representation_seed"], rl_seeds=cfg["rl_seeds"],
                    controls=["target_pen", "full"], target_demos_used_by_transferred_vaes=False,
                    policy_bc=False, fixed_total_train_examples=cfg["train_examples"], fixed_vae_updates=cfg["vae_steps"])
    write_json(plan / "manifest.json", manifest, immutable=True)
    print(json.dumps(manifest, indent=2))
    return manifest


def read_plan(plan, root=ROOT):
    plan = Path(root) / plan
    return plan, json.loads((plan / "config.json").read_text()), json.loads((plan / "manifest.json").read_text())


def train(plan, label, out, root=ROOT):
    import torch
    from latact.train_reps import train_vae
    from latact.action_reps import save_rep
    root = Path(root)
    plan, cfg, manifest = read_plan(plan, root)
    spec = json.loads((plan / "specs" / f"{label}.json").read_text())
    assert str(out) == spec["out"]
    assert label == "target_pen" or "pen" not in spec["sources"], "Target leakage"
    dataset = root / spec["dataset"]
    assert sha(dataset) == spec["dataset_sha256"]
    for task, digest in spec["source_demo_sha256"].items():
        assert sha(root / "data" / f"{task}_human.npz") == digest
    with np.load(dataset) as d:
        tr = dict(a=d["train_actions"], cond=np.empty((len(d["train_actions"]), 0), np.float32))
        va = dict(a=d["val_actions"], cond=np.empty((len(d["val_actions"]), 0), np.float32))
        assert len(tr["a"]) == cfg["train_examples"] and len(va["a"]) == cfg["validation_examples"]
        if label != "target_pen":
            assert not np.isin(np.r_[d["train_provenance"][:, 0], d["val_provenance"][:, 0]], TASKS.index("pen")).any()
    torch.set_num_threads(1)
    out = root / out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "args.json", dict(config=cfg, specification=spec))
    print(f"Training {label}: sources={spec['sources']}, train={len(tr['a'])}, validation={len(va['a'])}, steps={cfg['vae_steps']}", flush=True)
    rep, extra = train_vae(tr, va, cfg["latent_dim"], cfg["beta"], "none", cfg["vae_steps"], "cpu",
                           seed=cfg["representation_seed"], hidden=cfg["hidden"], layers=cfg["layers"])
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    path = out / "vae_none_z8_b0.001.pt"
    save_rep(rep, path, **extra, source_tasks=spec["sources"], target_task="pen", target_trained_control=label == "target_pen",
             canonical_actuators=spec["canonical_actuators"], source_dataset_sha256=spec["dataset_sha256"],
             seed=cfg["representation_seed"], split_seed=cfg["split_seed"], val_episodes=cfg["val_episodes"])
    write_json(out / "training_metrics.json", dict(**extra, checkpoint_sha256=sha(path)))
    print("Saved", path, flush=True)


def evaluate(plan, root=ROOT):
    import torch
    from latact.action_reps import load_rep
    from latact.train_reps import evaluate as rep_metrics
    root = Path(root)
    plan, cfg, manifest = read_plan(plan, root)
    target = root / manifest["target_test"]
    assert sha(target) == manifest["target_test_sha256"]
    torch.set_num_threads(1)
    with np.load(target) as data:
        actions, episode = data["actions"], data["episode"]
    result = {}
    for label in manifest["specs"]:
        spec = json.loads((plan / "specs" / f"{label}.json").read_text())
        folder = root / spec["out"]
        assert (folder / "DONE").exists(), f"Representation not complete: {label}"
        rep = load_rep(str(folder / "vae_none_z8_b0.001.pt"))
        torch.manual_seed(12345)
        c = np.empty((len(actions), 0), np.float32)
        metrics = rep_metrics(rep, actions, c, n_prior=cfg["prior_samples"], device="cpu")
        with torch.no_grad():
            a = torch.as_tensor(actions)
            rec = rep.decode(rep.encode(a, torch.as_tensor(c)), torch.as_tensor(c)).numpy()
        with np.load(root / spec["dataset"]) as source:
            mean_action = source["train_actions"].mean(0)
        result[label] = dict(source_tasks=spec["sources"], source_count=0 if label == "target_pen" else len(spec["sources"]),
                             target_trained_control=label == "target_pen", target_episodes=np.unique(episode).tolist(),
                             target_steps=len(actions), **metrics,
                             zero_action_mse=float(np.mean(actions**2)),
                             source_mean_action_mse=float(np.mean((actions-mean_action)**2)),
                             per_joint_mse=np.mean((actions-rec)**2, axis=0).tolist(),
                             per_episode_mse={str(e): float(np.mean((actions[episode == e]-rec[episode == e])**2)) for e in np.unique(episode)})
        print(label, metrics, flush=True)
    out = root / "runs_gpu" / cfg["group"] / "summary"
    write_json(out / "target_reconstruction.json", result)
    import pandas as pd
    rows = [dict(condition=k, **{n:v for n,v in m.items() if n not in ["per_joint_mse", "per_episode_mse", "target_episodes"]}) for k,m in result.items()]
    pd.DataFrame(rows).to_csv(out / "target_reconstruction.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    labels = list(result)
    colors = ["gray" if result[k]["target_trained_control"] else plt.get_cmap("tab10")(result[k]["source_count"]-1) for k in labels]
    for ax, metric, title in zip(axes, ["recon_mse", "r2", "prior_bestN"],
                                 ["Reconstruction MSE ↓", "Reconstruction R² ↑", f"Prior best-of-{cfg['prior_samples']} MSE ↓"]):
        ax.bar(range(len(labels)), [result[k][metric] for k in labels], color=colors)
        ax.set_xticks(range(len(labels)), [k.replace("src_", "").replace("_", "+") for k in labels], rotation=50, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Pen held-out demonstrations: source-only frozen VAEs; gray = Pen-trained control\n"
                 f"8D latent; {cfg['train_examples']} training examples and {cfg['vae_steps']} updates per VAE")
    fig.savefig(out / "target_reconstruction.png", dpi=160)
    fig.savefig(out / "target_reconstruction.pdf")
    plt.close(fig)


def summarize(plan, root=ROOT):
    import pandas as pd
    from latact.plots import load_runs, curves
    root = Path(root)
    plan, cfg, manifest = read_plan(plan, root)
    runs = root / "runs_gpu" / cfg["group"]
    df = load_runs(str(runs / "ppo"))
    if df.empty:
        return
    out = runs / "summary"
    out.mkdir(exist_ok=True)
    rows = []
    for (rep, seed), d in df.groupby(["rep", "seed"]):
        d = d.sort_values("step")
        folder = runs / "ppo/pen" / rep / cfg["obs_mode"] / seed
        initial = json.loads((folder / "initial_eval.json").read_text())
        x = np.r_[0, d.step.to_numpy()]
        y = np.r_[initial["eval_success"], d.eval_success.to_numpy()]
        reached = x[y >= .9]
        rows.append(dict(condition=rep, seed=seed, complete=(folder/"DONE").exists(), steps=int(d.step.iloc[-1]),
                         final_success=float(d.eval_success.iloc[-1]), late_success=float(d.eval_success.tail(3).mean()),
                         initial_success=initial["eval_success"], success_auc=float(np.trapezoid(y, x)/x[-1]),
                         first_eval_90_steps=float(reached[0]) if len(reached) else np.nan,
                         final_return=float(d.eval_return.iloc[-1])))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "rl_per_seed.csv", index=False)
    per_seed.groupby("condition").agg(seeds=("seed", "count"), complete=("complete", "sum"),
                                      mean_success=("late_success", "mean"), sd_success=("late_success", "std")).to_csv(out / "rl_summary.csv")
    per_seed.groupby("condition").agg(seeds=("seed", "count"), complete=("complete", "sum"),
                                      mean_auc=("success_auc", "mean"), sd_auc=("success_auc", "std"),
                                      mean_initial_success=("initial_success", "mean"),
                                      mean_first_90_steps=("first_eval_90_steps", "mean")).to_csv(out / "sample_efficiency.csv")
    curves([], str(out / "learning_curves.png"), data=df)
    status = dict(planned_ppo=manifest["ppo_runs"], completed_ppo=int(per_seed.complete.sum()))
    write_json(out / "completion.json", status)
    print(json.dumps(status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "summarize"])
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--label")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.plan)
    elif args.action == "train":
        if not args.label or not args.out:
            parser.error("train requires --label and --out")
        train(args.plan, args.label, args.out)
    else:
        (evaluate if args.action == "evaluate" else summarize)(args.plan)
