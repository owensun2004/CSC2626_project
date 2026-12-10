"""Run trusted local commands with bounded CPU/GPU concurrency and retryable failures."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time


def output_dir(command):
    words = shlex.split(command)
    return Path(words[words.index("--out") + 1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobfile", type=Path)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--gpus", default=None)
    p.add_argument("--per_gpu", type=int, default=1)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    si, sn = map(int, args.shard.split("/"))
    if args.jobs < 1 or args.per_gpu < 1 or sn < 1 or not 0 <= si < sn:
        p.error("concurrency and shard values must be positive and valid")
    commands = [s for line in args.jobfile.read_text().splitlines() if (s := line.strip()) and not s.startswith("#")]
    commands = [c for i, c in enumerate(commands) if i % sn == si]
    slots = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)] if args.gpus else [None] * args.jobs
    if args.dry_run:
        for command in commands:
            print(command)
        print(f"{len(commands)} jobs; {len(slots)} concurrent slots")
        return
    pending, running = list(commands), {}
    failed, completed, skipped = 0, 0, 0

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)

    def finish(slot):
        nonlocal failed, completed
        process, out, log = running.pop(slot)
        log.close()
        if process.returncode == 0:
            (out / "DONE").write_text("success\n")
            (out / "FAILED").unlink(missing_ok=True)
            completed += 1
        else:
            (out / "FAILED").write_text(f"exit_code={process.returncode}\n")
            failed += 1
        (out / "CLAIM").unlink(missing_ok=True)
        print(time.strftime("%H:%M:%S"), "finished", out, f"exit={process.returncode}", flush=True)

    try:
        while pending or running:
            for slot, (process, _, _) in list(running.items()):
                if process.poll() is not None:
                    finish(slot)
            for slot, gpu in enumerate(slots):
                if slot in running or not pending:
                    continue
                command = pending.pop(0)
                out = output_dir(command)
                if (out / "DONE").exists():
                    skipped += 1
                    continue
                out.mkdir(parents=True, exist_ok=True)
                try:
                    with (out / "CLAIM").open("x") as f:
                        json.dump(dict(host=socket.gethostname(), runner_pid=os.getpid(), command=command), f)
                except FileExistsError:
                    skipped += 1
                    continue
                env = dict(os.environ)
                env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
                env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
                env.setdefault("OMP_NUM_THREADS", "1")
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                if gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                log = (out / "log.txt").open("w")
                try:
                    (out / "runner.json").write_text(json.dumps(dict(
                        host=socket.gethostname(), runner_pid=os.getpid(), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        command=command, cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES"),
                        slurm_job_id=env.get("SLURM_JOB_ID"), slurm_array_job_id=env.get("SLURM_ARRAY_JOB_ID"),
                        slurm_array_task_id=env.get("SLURM_ARRAY_TASK_ID")), indent=2) + "\n")
                    process = subprocess.Popen(command, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                except BaseException:
                    log.close()
                    (out / "CLAIM").unlink(missing_ok=True)
                    raise
                running[slot] = process, out, log
                print(time.strftime("%H:%M:%S"), "start", out, f"gpu={gpu}", flush=True)
            if running:
                time.sleep(1)
    finally:
        for slot, (process, _, _) in list(running.items()):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            finish(slot)
    print(f"Completed={completed}, failed={failed}, skipped/claimed={skipped}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
