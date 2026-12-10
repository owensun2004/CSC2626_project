"""Run the prepared Pen transfer pilot with bounded concurrency and phase status.

Source VAE fitting and CPU/GPU validation run together. Target reconstruction is
then measured, followed by scratch PPO. Existing DONE/CLAIM protection prevents
duplicate experiments. A single exclusive supervisor claim protects the pipeline.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def counts(queue):
    result = dict(planned=0, done=0, running=0, failed=0, pending=0)
    for line in queue.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        words = shlex.split(line)
        folder = ROOT / words[words.index("--out")+1]
        state = "done" if (folder/"DONE").exists() else "running" if (folder/"CLAIM").exists() else "failed" if (folder/"FAILED").exists() else "pending"
        result[state] += 1
        result["planned"] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("experiments/transfer_pen_v1"))
    parser.add_argument("--gpus", default="0")
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = json.loads((args.plan / "config.json").read_text())
    directory = ROOT / "runs_gpu" / cfg["group"] / "monitor"
    directory.mkdir(parents=True, exist_ok=True)
    claim = directory / "CLAIM"
    with claim.open("x") as f:
        json.dump(dict(pid=os.getpid(), host=socket.gethostname(), started_utc=now()), f)
    record = dict(pid=os.getpid(), host=socket.gethostname(), started_utc=now(), plan=str(args.plan),
                  gpus=args.gpus, cpu_jobs=cfg["cpu_jobs"], gpu_jobs_per_device=cfg["gpu_jobs"], phase="starting", children=[])
    children, handles = [], []

    def update(phase=None):
        if phase:
            record["phase"] = phase
        record.update(last_check_utc=now(), representations=counts(args.plan/"reps.txt"), ppo=counts(args.plan/"ppo.txt"))
        atomic(directory / "status.json", record)

    def launch(command, log_name):
        handle = (directory / log_name).open("a")
        handles.append(handle)
        child = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        children.append(child)
        record["children"].append(dict(pid=child.pid, command=command, log=str(directory/log_name)))
        update()
        return child

    def wait(child):
        while child.poll() is None:
            update()
            time.sleep(10)
        update()
        if child.returncode:
            raise RuntimeError(f"Child {child.pid} failed with exit code {child.returncode}; inspect phase logs")

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        update("representations_and_validation")
        reps = launch([sys.executable, "scripts/run_queue.py", str(args.plan/"reps.txt"), "--jobs", str(cfg["cpu_jobs"])], "representations.log")
        validation = ROOT / "runs_gpu" / cfg["group"] / "validation/pen.json"
        hashes = {name: hashlib.sha256((ROOT/"latact"/name).read_bytes()).hexdigest() for name in ("envs.py", "mjx_env.py", "demos.py")}
        old = json.loads(validation.read_text()) if validation.exists() else {}
        if not (old.get("checks_passed") and old.get("source_hashes") == hashes):
            validation.parent.mkdir(parents=True, exist_ok=True)
            check = launch([sys.executable, "-m", "latact.validate_mjx", "--task", "pen", "--n", "128",
                            "--rollouts", "8", "--strict", "--out", str(validation)], "validation.log")
            wait(check)
        wait(reps)
        status = counts(args.plan/"reps.txt")
        assert status["done"] == status["planned"], status
        update("target_reconstruction")
        wait(launch([sys.executable, "-m", "latact.transfer", "evaluate", "--plan", str(args.plan)], "reconstruction.log"))
        update("waiting_for_gpu")
        while True:
            result = subprocess.run(["nvidia-smi", "-i", args.gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    text=True, capture_output=True, check=True)
            if all(int(line.strip()) < 2048 for line in result.stdout.splitlines()):
                break
            update()
            time.sleep(30)
        update("ppo")
        wait(launch([sys.executable, "scripts/run_queue.py", str(args.plan/"ppo.txt"), "--gpus", args.gpus,
                     "--per_gpu", str(cfg["gpu_jobs"])], "ppo.log"))
        status = counts(args.plan/"ppo.txt")
        assert status["done"] == status["planned"], status
        update("summarizing")
        wait(launch([sys.executable, "-m", "latact.transfer", "summarize", "--plan", str(args.plan)], "summary.log"))
        record["finished_utc"] = now()
        update("complete")
        (directory / "DONE").write_text(now()+"\n")
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        update("failed")
        raise
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for handle in handles:
            handle.close()
        claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
