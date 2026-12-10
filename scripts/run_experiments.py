"""Run staged Door/Hammer experiments from a generated queue directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["data", "validate", "reps", "bc", "ppo", "ppo_bc", "sigma", "all"])
    p.add_argument("--config", type=Path, default=Path("experiments/extension_v1"))
    p.add_argument("--gpus", default="0")
    p.add_argument("--per_gpu", type=int, default=2)
    p.add_argument("--cpu_jobs", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check-only", action="store_true", help="check stage prerequisites without starting jobs")
    args = p.parse_args()
    if args.check_only and args.stage in ["data", "validate", "all"]:
        p.error("--check-only supports reps, bc, ppo, ppo_bc, or sigma")
    cfg = json.loads((ROOT / args.config / "config.json").read_text())
    stages = ["data", "validate", "reps", "bc", "ppo", "ppo_bc", "sigma"] if args.stage == "all" else [args.stage]

    def run(command):
        print(" ".join(map(str, command)), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)

    for stage in stages:
        if stage == "data":
            run([sys.executable, "scripts/prepare_data.py", "--tasks", *cfg["tasks"]])
            continue
        if stage == "validate":
            for task in cfg["tasks"]:
                out = f"runs_gpu/{cfg['group']}/validation/{task}.json"
                run([sys.executable, "-m", "latact.validate_mjx", "--task", task,
                     "--n", "128", "--rollouts", "8", "--strict", "--out", out])
            continue
        if not args.dry_run:
            for task in cfg["tasks"]:
                if not (ROOT / "data" / f"{task}_human.npz").exists():
                    p.error("prepared datasets are missing; run the data stage")
                if stage != "reps":
                    report = ROOT / f"runs_gpu/{cfg['group']}/validation/{task}.json"
                    if not report.exists() or not json.loads(report.read_text()).get("checks_passed"):
                        p.error(f"validation is missing or failed for {task}; run the validate stage")
                    import hashlib
                    hashes = {name: hashlib.sha256((ROOT / "latact" / name).read_bytes()).hexdigest()
                              for name in ["envs.py", "mjx_env.py", "demos.py"]}
                    if json.loads(report.read_text()).get("source_hashes") != hashes:
                        p.error("simulator/demo source changed since validation; rerun the validate stage")
            # Check every job's inputs before any long-running work starts.
            import shlex
            for line in (ROOT / args.config / f"{stage}.txt").read_text().splitlines():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                words = shlex.split(line)
                for flag in ["--rep", "--bc_checkpoint"]:
                    if flag in words:
                        value = words[words.index(flag) + 1]
                        if value != "full" and not (ROOT / value).is_file():
                            p.error(f"missing prerequisite {value}; finish the reps/BC stages first")
                        if flag == "--bc_checkpoint" and not (ROOT / value).with_name("DONE").exists():
                            p.error(f"BC job is not complete: {value}; finish the BC stage first")
        if args.check_only:
            print(f"{stage}: prerequisites ready; no jobs launched.", flush=True)
            continue
        command = [sys.executable, "scripts/run_queue.py", str(args.config / f"{stage}.txt")]
        if stage == "reps":
            command += ["--jobs", str(args.cpu_jobs)]
        else:
            command += ["--gpus", args.gpus, "--per_gpu", str(args.per_gpu)]
        if args.dry_run:
            command += ["--dry-run"]
            subprocess.run(command, cwd=ROOT, check=True)
        else:
            run(command)


if __name__ == "__main__":
    main()
