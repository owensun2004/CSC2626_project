"""Measure production-size PPO jobs at different process concurrency levels."""
import argparse
import atexit
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    p.add_argument("--steps", type=int, default=1_048_576)
    p.add_argument("--jobs", type=int, default=4, help="same balanced task workload at each concurrency level")
    p.add_argument("--out", type=Path, default=Path("runs_gpu/extension_v1/benchmark"))
    args = p.parse_args()
    if args.jobs < 1 or any(level < 1 for level in args.levels):
        p.error("jobs and concurrency levels must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    children = []

    def cleanup():
        for process in children:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    atexit.register(cleanup)
    results = []
    for level in args.levels:
        pending = [(i, ["door", "hammer"][i % 2]) for i in range(args.jobs)]
        running, finished = [], []
        start, peak = time.monotonic(), 0
        while pending or running:
            while pending and len(running) < level:
                job_id, task = pending.pop(0)
                out = args.out / f"parallel{level}" / f"{task}_{job_id}"
                out.mkdir(parents=True, exist_ok=True)
                log = (out / "log.txt").open("w")
                command = [sys.executable, "-u", "-m", "latact.ppo_jax", "--task", task,
                           "--total_steps", str(args.steps), "--init_logstd", "-1", "--seed", "97", "--out", str(out)]
                env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                children.append(process)
                running.append((process, task, out, log))
            memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            peak = max(peak, int(memory.splitlines()[0]))
            for job in running[:]:
                process, task, out, log = job
                if process.poll() is not None:
                    log.close()
                    if process.returncode:
                        raise RuntimeError(f"{task} failed; see {out / 'log.txt'}")
                    with (out / "train.csv").open() as f:
                        final = list(csv.DictReader(f))[-1]
                    finished.append(dict(task=task, cumulative_sps=int(final["sps"])))
                    running.remove(job)
            time.sleep(0.5)
        result = dict(concurrency=level, wall_seconds=time.monotonic()-start, peak_gpu_memory_mib=peak, jobs=finished)
        results.append(result)
        print(json.dumps(result), flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
