"""Claim independent jobs from the Fir queue; prepare each BC prerequisite on demand."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

from hybrid import ROOT, commands, preflight, utc, words


def verify_device(env):
    """Reject a broken allocation before it consumes experiment attempts."""
    code = ("import jax,jax.numpy as jnp; "
            "assert jax.default_backend()=='gpu',jax.devices(); "
            "x=(jnp.ones(1)+1).block_until_ready(); assert float(x[0])==2; print(jax.devices())")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(env, JAX_PLATFORMS="cuda"),
                            text=True, capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError(f"CUDA allocation health check failed: {result.stderr[-3000:]}")
    print(json.dumps(dict(event="device_ready", gpu=env["CUDA_VISIBLE_DEVICES"], devices=result.stdout.strip(), time=utc())), flush=True)


def claim(out, command):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return False
    try:
        with (out / "CLAIM").open("x") as f:
            json.dump(dict(host=socket.gethostname(), runner_pid=os.getpid(), command=command,
                           slurm_job_id=os.environ.get("SLURM_JOB_ID")), f)
    except FileExistsError:
        return False
    if (out / "DONE").exists():
        (out / "CLAIM").unlink(missing_ok=True)
        return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allocation-seconds", type=int, default=10800)
    p.add_argument("--start-reserve", type=int, default=5400)
    p.add_argument("--kind", required=True)
    args = p.parse_args()
    os.chdir(ROOT)
    devices = [x for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x]
    assert devices and 0 < args.start_reserve < args.allocation_seconds
    jobs = commands("fir", "ppo_all")
    bc = {words(c)["--out"]: c for c in commands("fir", "bc")}
    stop, mutex = threading.Event(), threading.Lock()
    children, seen = {}, set()
    start = time.monotonic()

    def interrupt(signum, frame):
        stop.set()
        with mutex:
            for process in children.values():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def execute(command, env):
        out = ROOT / words(command)["--out"]
        old = json.loads((out / "attempt.json").read_text()) if (out / "attempt.json").exists() else {}
        attempt = old.get("attempt", 0) + 1
        if attempt > 2:
            raise RuntimeError(f"Two attempts already failed: {out}")
        (out / "attempt.json").write_text(json.dumps(dict(attempt=attempt, started=utc())))
        (out / "FAILED").unlink(missing_ok=True)
        if (out / "log.txt").exists():
            (out / "log.txt").replace(out / f"log.previous-{attempt}.txt")
        preflight([command])
        (out / "runner.json").write_text(json.dumps(dict(host=socket.gethostname(), runner_pid=os.getpid(),
            started_utc=utc(), command=command, cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"],
            slurm_job_id=env.get("SLURM_JOB_ID"), slurm_array_job_id=env.get("SLURM_ARRAY_JOB_ID"),
            slurm_array_task_id=env.get("SLURM_ARRAY_TASK_ID"), allocation_kind=args.kind), indent=2))
        print(json.dumps(dict(event="start", out=str(out.relative_to(ROOT)), gpu=env["CUDA_VISIBLE_DEVICES"], time=utc())), flush=True)
        with (out / "log.txt").open("w") as log:
            process = subprocess.Popen([sys.executable, *shlex.split(command)[1:]], cwd=ROOT, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            with mutex:
                children[process.pid] = process
            if stop.is_set():
                process.terminate()
            code = process.wait()
            with mutex:
                children.pop(process.pid, None)
        if code:
            raise RuntimeError(f"exit_code={code}: {out}")
        (out / "DONE").write_text("success\n")
        (out / "FAILED").unlink(missing_ok=True)
        print(json.dumps(dict(event="done", out=str(out.relative_to(ROOT)), time=utc())), flush=True)

    def ensure_bc(command, env):
        checkpoint = words(command).get("--bc_checkpoint")
        if not checkpoint:
            return
        out = (ROOT / checkpoint).parent
        prerequisite = bc[str(Path(checkpoint).parent)]
        deadline = time.monotonic() + 1500
        while not (out / "DONE").exists():
            if stop.is_set():
                raise RuntimeError("Allocation interrupted while waiting for BC")
            if claim(out, prerequisite):
                try:
                    execute(prerequisite, env)
                except BaseException as e:
                    (out / "FAILED").write_text(str(e) + "\n")
                    raise
                finally:
                    (out / "CLAIM").unlink(missing_ok=True)
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"BC prerequisite did not finish within 25 minutes: {out}")
            stop.wait(5)

    def worker(device):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        failures = 0
        try:
            verify_device(env)
        except BaseException as e:
            print(json.dumps(dict(event="device_unhealthy", gpu=device, error=str(e), time=utc())), flush=True)
            return 1
        for command in jobs:
            if stop.is_set() or time.monotonic() - start >= args.allocation_seconds - args.start_reserve:
                break
            out = ROOT / words(command)["--out"]
            with mutex:
                if str(out) in seen:
                    continue
                seen.add(str(out))
            if not claim(out, command):
                continue
            try:
                ensure_bc(command, env)
                execute(command, env)
            except BaseException as e:
                (out / "FAILED").write_text(str(e) + "\n")
                print(json.dumps(dict(event="failed", out=str(out), error=str(e), time=utc())), flush=True)
                failures += 1
                # Do not let one broken device fail every remaining experiment.
                return failures
            finally:
                (out / "CLAIM").unlink(missing_ok=True)
        return failures

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        failures = sum(pool.map(worker, devices))
    print(json.dumps(dict(event="allocation_finished", failures=failures, time=utc())), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
