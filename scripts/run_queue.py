"""Run shell commands from a text file (one per line) with bounded parallelism.
Skips a command if its --out dir already has a DONE marker.
  CPU jobs: python scripts/run_queue.py jobs.txt --jobs 24
  GPU jobs: python scripts/run_queue.py jobs.txt --gpus 0,1 --per_gpu 1     (sets CUDA_VISIBLE_DEVICES per job)
Optional --shard i/n runs only lines with index % n == i (to split one job file across machines).
"""
import argparse
import os
import re
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("jobfile")
p.add_argument("--jobs", type=int, default=24)
p.add_argument("--gpus", default=None)
p.add_argument("--per_gpu", type=int, default=1)
p.add_argument("--shard", default="0/1")
a = p.parse_args()
si, sn = map(int, a.shard.split("/"))
cmds = [l.strip() for l in open(a.jobfile) if l.strip() and not l.startswith("#")]
cmds = [c for i, c in enumerate(cmds) if i % sn == si]
slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)] if a.gpus else [None] * a.jobs
running = {}  # slot index -> Popen
for c in cmds:
    out = re.search(r"--out (\S+)", c).group(1)
    if os.path.exists(f"{out}/DONE") or os.path.exists(f"{out}/CLAIM"):
        continue
    while True:
        for s, r in list(running.items()):
            if r.poll() is not None:
                del running[s]
        free = [s for s in range(len(slots)) if s not in running]
        if free:
            break
        time.sleep(5)
    s = free[0]
    os.makedirs(out, exist_ok=True)
    try:  # atomic claim, checked only once a slot is free (another worker may have taken it meanwhile)
        os.close(os.open(f"{out}/CLAIM", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        continue
    if os.path.exists(f"{out}/DONE"):
        continue
    env = dict(os.environ)
    if slots[s] is not None:
        env["CUDA_VISIBLE_DEVICES"] = slots[s]
    print(time.strftime("%H:%M:%S"), "start", out, "gpu" if slots[s] else "", slots[s] or "", flush=True)
    running[s] = subprocess.Popen(f"({c}) > {out}/log.txt 2>&1 && touch {out}/DONE", shell=True, env=env)
for r in running.values():
    r.wait()
print("all done", flush=True)
