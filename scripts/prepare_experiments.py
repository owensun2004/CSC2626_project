"""Generate reproducible Door/Hammer queues; does not launch training."""
import argparse
import itertools
import json
from pathlib import Path
import shlex


REP_NAMES = ["full", "pca8", "dct8", "vae8none", "vae8hand", "vae8obs"]


def representation(task, name, obs, group):
    root = f"reps/{task}/{group}"
    if name == "full":
        return "full"
    if name in ["pca8", "dct8"]:
        return f"{root}/{name[:3]}_k8.pt"
    cond = obs if name == "vae8obs" else name.removeprefix("vae8")
    return f"{root}/vae_{cond}_z8_b0.001.pt"


def generate(group="extension_v1", seeds=(0, 1, 2), total_steps=50_000_000, num_envs=4096):
    queues = {k: [] for k in ["reps", "bc", "ppo", "ppo_bc", "sigma"]}
    tasks, observations = ["door", "hammer"], ["std", "priv"]
    for task in tasks:
        queues["reps"].append(shlex.join([
            "python", "-m", "latact.train_reps", "--task", task, "--demos", f"data/{task}_human.npz",
            "--out", f"reps/{task}/{group}", "--dims", "8", "--linear", "--conds", "none,hand,std,priv",
            "--betas", "0.001", "--steps", "20000", "--device", "cpu", "--seed", "0",
            "--val_episodes", "5", "--split_seed", "0", "--threads", "1",
        ]))
    for task, obs, name, seed in itertools.product(tasks, observations, REP_NAMES, seeds):
        default_logstd = -1 if name == "full" else 0
        prefix = ["python", "-m", "latact.ppo_jax", "--task", task, "--obs_mode", obs,
                  "--rep", representation(task, name, obs, group), "--seed", str(seed),
                  "--total_steps", str(total_steps), "--num_envs", str(num_envs),
                  "--unroll", "32", "--minibatches", "32", "--bc_val_episodes", "5",
                  "--demo_split_seed", "0", "--eval_initial"]
        bc_out = f"runs_gpu/{group}/bc/{task}/{name}/{obs}/s{seed}"
        bc_prefix = prefix.copy()
        bc_prefix[bc_prefix.index("--num_envs") + 1] = "64"
        queues["bc"].append(shlex.join(bc_prefix + ["--bc_demos", f"data/{task}_human.npz", "--bc_steps", "5000",
                            "--bc_only", "--init_logstd", str(default_logstd), "--out", bc_out]))
        for stage in ["ppo", "ppo_bc"]:
            ck = ["--bc_checkpoint", f"{bc_out}/bc.pkl"] if stage == "ppo_bc" else []
            out = f"runs_gpu/{group}/{stage}/{task}/{name}/{obs}/s{seed}"
            queues[stage].append(shlex.join(prefix + ck + ["--init_logstd", str(default_logstd), "--out", out]))
            # The matching default-sigma runs are reused from the main study.
            if obs == "std" and name in ["full", "pca8", "vae8hand", "vae8obs"] and seed in seeds[:2]:
                alt_logstd = 0 if name == "full" else -1
                label = f"{name}_{stage}_ls{alt_logstd}"
                out = f"runs_gpu/{group}/sigma/{task}/{label}/{obs}/s{seed}"
                queues["sigma"].append(shlex.join(prefix + ck + ["--init_logstd", str(alt_logstd), "--out", out]))
    return queues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", default="extension_v1")
    p.add_argument("--out", type=Path, default=Path("experiments/extension_v1"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--total_steps", type=int, default=50_000_000)
    p.add_argument("--num_envs", type=int, default=4096)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        p.error("seeds must be unique")
    queues = generate(args.group, tuple(args.seeds), args.total_steps, args.num_envs)
    args.out.mkdir(parents=True, exist_ok=True)
    for stage, commands in queues.items():
        (args.out / f"{stage}.txt").write_text("\n".join(commands) + "\n")
    config = dict(group=args.group, tasks=["door", "hammer"], observations=["std", "priv"],
                  representations=REP_NAMES, seeds=args.seeds, total_steps=args.total_steps,
                  num_envs=args.num_envs, reward="original DAPG dense rewards with corrected distance signs",
                  latent_dim=8, beta=0.001, representation_seed=0, demo_split_seed=0, val_episodes=5,
                  default_sigma=dict(full="exp(-1)", latent=1.0),
                  counts={k: len(v) for k, v in queues.items()})
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
