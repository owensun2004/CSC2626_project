"""Prepare, run, and inspect the disjoint local/Fir experiment split."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/extension_v1/hybrid"
STAGES = ("bc", "ppo", "ppo_bc", "sigma")


def utc():
    return datetime.now(timezone.utc).isoformat()


def words(command):
    w = shlex.split(command)
    return {flag: w[i + 1] for i, flag in enumerate(w[:-1]) if flag.startswith("--")}


def commands(site, stage):
    return [line for line in (PLAN / site / f"{stage}.txt").read_text().splitlines() if line.strip()]


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    source = PLAN.parent
    existing = json.loads((PLAN / "manifest.json").read_text()) if (PLAN / "manifest.json").exists() else None
    if existing and existing.get("ownership_revision"):
        expected = {line for stage in STAGES for line in (source / f"{stage}.txt").read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")}
        actual = [line for site in ("local", "fir") for stage in ("bc", "ppo_all") for line in commands(site, stage)]
        assert len(actual) == len(set(actual)) and set(actual) == expected, "Revised ownership is incomplete or duplicated"
        print(json.dumps(existing, indent=2))
        return
    queues = {site: {stage: [] for stage in STAGES} for site in ("local", "fir")}
    hashes = {}
    for stage in STAGES:
        path = source / f"{stage}.txt"
        hashes[stage] = hashlib.sha256(path.read_bytes()).hexdigest()
        for command in path.read_text().splitlines():
            if not command.strip() or command.lstrip().startswith("#"):
                continue
            opts = words(command)
            site = "local" if (opts["--task"], opts["--seed"]) == ("door", "0") else "fir"
            queues[site][stage].append(command)
    manifest = dict(source_hashes=hashes, target_hours=12, local_task="door", local_seed=0,
                    local_concurrency=2, fir_concurrency=12,
                    counts={site: {s: len(q) for s, q in stages.items()} for site, stages in queues.items()})
    outputs = [{words(c)["--out"] for cs in queues[site].values() for c in cs} for site in queues]
    assert outputs[0].isdisjoint(outputs[1]) and len(outputs[0] | outputs[1]) == 248
    for site, stages in queues.items():
        bc_outputs = {words(c)["--out"] for c in stages["bc"]}
        for stage in ("ppo", "ppo_bc", "sigma"):
            for command in stages[stage]:
                ck = words(command).get("--bc_checkpoint")
                assert ck is None or str(Path(ck).parent) in bc_outputs, (site, ck)
    if (PLAN / "manifest.json").exists():
        assert json.loads((PLAN / "manifest.json").read_text()) == manifest, "Existing split differs; do not overwrite an active plan"
    else:
        for site, stages in queues.items():
            directory = PLAN / site
            directory.mkdir(parents=True, exist_ok=True)
            for stage, lines in stages.items():
                (directory / f"{stage}.txt").write_text("\n".join(lines) + "\n")
            # Pair the main branches first; run the additional sigma ablations last.
            main = [c for pair in itertools.zip_longest(stages["ppo"], stages["ppo_bc"]) for c in pair if c]
            (directory / "ppo_all.txt").write_text("\n".join(main + stages["sigma"]) + "\n")
        atomic_json(PLAN / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def preflight(lines, allow_future_bc=False):
    expected_hashes = {name: hashlib.sha256((ROOT / "latact" / name).read_bytes()).hexdigest()
                       for name in ("envs.py", "mjx_env.py", "demos.py")}
    for task in {words(c)["--task"] for c in lines}:
        assert (ROOT / "data" / f"{task}_human.npz").is_file(), f"Missing {task} demonstrations"
        report = json.loads((ROOT / f"runs_gpu/extension_v1/validation/{task}.json").read_text())
        assert report["checks_passed"] and report["source_hashes"] == expected_hashes, f"Stale/failed validation: {task}"
    for command in lines:
        opts = words(command)
        rep = opts["--rep"]
        assert rep == "full" or (ROOT / rep).is_file(), f"Missing representation: {rep}"
        ck = opts.get("--bc_checkpoint")
        if ck and not allow_future_bc:
            assert (ROOT / ck).is_file() and (ROOT / ck).with_name("DONE").is_file(), f"BC not complete: {ck}"


def run_local():
    manifest = json.loads((PLAN / "manifest.json").read_text())
    atomic_json(ROOT / "logs/hybrid-local-process.json", dict(pid=os.getpid(), host=socket.gethostname(), started=utc()))
    for stage in ("bc", "ppo_all"):
        preflight(commands("local", stage))
        subprocess.run([sys.executable, "scripts/run_queue.py", str((PLAN / "local" / f"{stage}.txt").relative_to(ROOT)),
                        "--gpus", "0", "--per_gpu", str(manifest["local_concurrency"])], cwd=ROOT, check=True)


def run_array(stage, index):
    lines = commands("fir", stage)
    assert 0 <= index < len(lines)
    preflight([lines[index]])
    subprocess.run([sys.executable, "scripts/run_queue.py", str((PLAN / "fir" / f"{stage}.txt").relative_to(ROOT)),
                    "--jobs", "1", "--shard", f"{index}/{len(lines)}"], cwd=ROOT, check=True)


def snapshot(site):
    counts, active, failures = {}, [], []
    for stage in ("bc", "ppo_all"):
        total = Counter()
        for command in commands(site, stage):
            opts = words(command)
            out = ROOT / opts["--out"]
            state = ("done" if (out / "DONE").exists() else "failed" if (out / "FAILED").exists()
                     else "running" if (out / "CLAIM").exists() else "pending")
            total[state] += 1
            record = dict(out=opts["--out"], state=state, task=opts["--task"], seed=opts["--seed"])
            if state == "running":
                try:
                    with (out / "train.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    if rows:
                        record["latest_training"] = rows[-1]
                except (FileNotFoundError, OSError, csv.Error):
                    pass
                active.append(record)
            if state == "failed":
                try:
                    record["log_tail"] = (out / "log.txt").read_text(errors="replace")[-3000:]
                except OSError:
                    pass
                failures.append(record)
        counts[stage] = dict(planned=sum(total.values()), **total)
    report = dict(time_utc=utc(), site=site, host=socket.gethostname(), counts=counts, active=active, failures=failures)
    if site == "fir":
        try:
            p = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%T|%M|%R"],
                               capture_output=True, text=True, timeout=30)
            report["slurm"] = [line for line in p.stdout.splitlines() if "adroit-h" in line]
            if p.returncode:
                report["slurm_error"] = p.stderr
        except (OSError, subprocess.TimeoutExpired) as e:
            report["slurm_error"] = str(e)
    directory = ROOT / "runs_gpu/extension_v1/monitor" / site
    atomic_json(directory / "latest.json", report)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    atomic_json(directory / f"{stamp}.json", report)
    with (directory / "checks.jsonl").open("a") as f:
        f.write(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)
    return report


def watch(site, interval, checks):
    start = time.monotonic()
    for i in range(checks):
        while (remaining := start + i * interval - time.monotonic()) > 0:
            time.sleep(min(remaining, 60))
        report = snapshot(site)
        if all(c.get("done", 0) == c["planned"] for c in report["counts"].values()):
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "local", "array", "status", "watch"))
    parser.add_argument("--site", choices=("local", "fir"), default="local")
    parser.add_argument("--stage", choices=("bc", "ppo_all"), default="bc")
    parser.add_argument("--index", type=int)
    parser.add_argument("--interval", type=float, default=10800)
    parser.add_argument("--checks", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.interval <= 0 or args.checks < 1:
        parser.error("interval and checks must be positive")
    if args.action == "prepare":
        prepare()
    elif args.action == "check":
        preflight(commands(args.site, "bc") + commands(args.site, "ppo_all"), allow_future_bc=True)
        print(f"{args.site}: source validation, demonstrations, and representations ready")
    elif args.action == "local":
        run_local()
    elif args.action == "array":
        if args.index is None:
            parser.error("array requires --index")
        run_array(args.stage, args.index)
    elif args.action == "watch":
        watch(args.site, args.interval, args.checks)
    else:
        snapshot(args.site)
