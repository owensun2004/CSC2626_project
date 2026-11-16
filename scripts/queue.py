"""Run shell commands from a text file (one per line) with at most --jobs in parallel.
Skips a command if its --out dir already has a finished marker (DONE). Usage:
  nohup python scripts/queue.py jobs.txt --jobs 24 > queue.log 2>&1 &
"""
import argparse
import os
import re
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("jobfile")
p.add_argument("--jobs", type=int, default=24)
a = p.parse_args()
cmds = [l.strip() for l in open(a.jobfile) if l.strip() and not l.startswith("#")]
running = []
for c in cmds:
    out = re.search(r"--out (\S+)", c).group(1)
    if os.path.exists(f"{out}/DONE"):
        continue
    while len(running) >= a.jobs:
        running = [r for r in running if r.poll() is None]
        time.sleep(5)
    os.makedirs(out, exist_ok=True)
    full = f"({c}) > {out}/log.txt 2>&1 && touch {out}/DONE"
    print(time.strftime("%H:%M:%S"), "start", out, flush=True)
    running.append(subprocess.Popen(full, shell=True))
for r in running:
    r.wait()
print("all done", flush=True)
