"""Continue the local queue after its original runner exits; never overlap launchers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from hybrid import ROOT, preflight, words


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait-pid", type=int, required=True)
    args = p.parse_args()
    os.chdir(ROOT)
    while Path(f"/proc/{args.wait_pid}").exists():
        try:
            if Path(f"/proc/{args.wait_pid}/stat").read_text().split()[2] == "Z":
                break
        except FileNotFoundError:
            break
        time.sleep(30)
    directory = ROOT / "experiments/extension_v1/hybrid/rebalance_0640"
    for stage in ("bc", "ppo_all"):
        path = directory / f"local_{stage}.txt"
        lines = path.read_text().splitlines()
        preflight(lines)
        subprocess.run([sys.executable, "scripts/run_queue.py", str(path), "--gpus", "0", "--per_gpu", "2"],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
