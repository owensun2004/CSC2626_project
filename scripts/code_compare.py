"""RL grasp + coding vs coding only vs coding + demo DMPs: 3 tasks x 3 seeds, each run until its success plateaus.

  python scripts/code_compare.py launch --seeds 0 [--jobs 9]   # run (or resume) these runs; blocks until all are done
  python scripts/code_compare.py status                         # rewrite + print runs_code/cmp/status.csv once
  python scripts/code_compare.py watch                          # print the status table every 30 s
  python scripts/code_compare.py test-plateau                   # unit tests of the plateau rule

Live files (open them any time):
  runs_code/cmp/progress.csv   one row per finished iteration (written by latact/code_agent.py)
  runs_code/cmp/status.csv     one row per run (rewritten every 60 s by `launch`)
  runs_code/cmp/logs/<run>.log
A run is never killed: when the plateau rule fires, `launch` writes <run>/STOP and the run ends after its current
iteration with the usual final held-out test of its best iteration.
"""
import argparse
import contextlib
import csv
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root: latact

ROOT = "runs_code/cmp"
PY = sys.executable
TASKS = ("door", "hammer", "relocate")
METHODS = {  # name -> (config, extra --set)
    "grasp_rl": ("latact/configs/code_agent_grasp.yaml", []),
    "code_only": ("latact/configs/code_agent.yaml", ["policy_api.dmp=false", "env.episode_steps=400"]),
    "code_dmp": ("latact/configs/code_agent.yaml", ["policy_api.dmp=true", "env.episode_steps=400"]),
}
LABEL = {"grasp_rl": "RL grasp + coding (ours)", "code_only": "Coding only", "code_dmp": "Coding only + demo DMPs"}
SEED_BASE = [1000, 2000, 3000]  # training seeds of seed k: SEED_BASE[k] .. + train_episodes - 1 (held-out: 5000..5099)

RULE = dict(min_iters=5, patience=4, min_gain=1 / 30 - 1e-6, min_slope=0.02, cap=5, saturated_iters=2)
COMMON = ["loop.train_episodes=30", "loop.test_episodes=100", "loop.test_every_iter=true", "loop.traj_episodes=0",
          "loop.dump_rollouts=true", "agent.tools=true", "agent.timeout=1800", "agent.max_turns=30",
          f"logging.progress_csv={ROOT}/progress.csv"]


def lib_dir(method, k):
    """Skill library of one (method, seed): its shared scope is shared by the 3 tasks of that method and seed, its
    task scopes by that task only; other methods / seeds never see it. Seed 0 ran before this with ONE library shared
    by all methods (runs_code/cmp/skill_lib); its runs keep that library (their config.yaml)."""
    return os.path.join(ROOT, "skill_lib") if k == 0 else os.path.join(ROOT, "skill_libs", f"{method}_s{k}")


# -------------------------------------------------------------------------------------------------- plateau rule
def plateau(s, rule=RULE):
    """s: per-iteration train success rates. -> (stop, reason, iters_since_best_improved, slope over the window)."""
    n = len(s)
    if n == 0:
        return False, "", 0, float("nan")
    if n >= rule["cap"]:   # also stops runs that were started with a higher loop.iterations
        return True, f"cap: reached the maximum of {rule['cap']} iterations", 0, float("nan")
    b = np.maximum.accumulate(np.asarray(s, float))
    since = n - 1 - int(np.argmax(b >= b[-1] - 1e-9))  # iterations since the best-so-far last rose
    P = rule["patience"]
    w = np.asarray(s[-P:], float)
    slope = float(np.polyfit(np.arange(len(w)), w, 1)[0]) if len(w) >= 2 else float("nan")
    if n < rule["min_iters"] or n <= P:   # every run gets min_iters iterations, saturated or not
        return False, "", since, slope
    k = rule["saturated_iters"]
    if all(x >= 1 - 1e-9 for x in s[-k:]):
        return True, f"saturated: 100% train success in the last {k} iterations", since, slope
    gain = b[-1] - b[-1 - P]
    if gain >= rule["min_gain"]:
        return False, "", since, slope
    if slope >= rule["min_slope"]:
        return False, "", since, slope
    return True, (f"plateau: best train success unchanged for {P} iterations (gain {gain:+.3f}) and slope "
                  f"{slope:+.3f}/iter < {rule['min_slope']}"), since, slope


def test_plateau():
    cases = [  # (curve, expected stop)
        ([0.1, 0.5, 0.7, 0.4, 0.8], False),                   # < patience since start: still rising
        ([0.1, 0.5, 0.8, 0.8, 0.7, 0.8, 0.8], True),          # flat at 0.8 for 4 iterations
        ([0.1, 0.5, 0.8, 0.3, 0.2, 0.9], False),              # dip then recover above the best
        ([0.5, 0.6, 0.6, 0.5, 0.55, 0.58, 0.6], False),       # slow upward trend: slope >= 2 pp / iter keeps it going
        ([0.2, 1.0, 1.0], False),                             # saturated early, but min 5 iterations
        ([0.2, 1.0, 0.9, 1.0, 1.0], True),                    # saturated after >= 5 iterations
        ([0.0, 0.0, 0.0, 0.0], False),                        # min 5 iterations
        ([0.0] * 5, True),                                    # nothing works and nothing moves
        ([0.6, 0.6, 0.6, 0.6, 0.6, 0.4, 0.2, 0.0], True),     # degrading for 4 iterations: best stuck, slope negative
    ]   # plateau logic, with the cap out of the way
    cap_cases = [([0.1] * (RULE["cap"] - 1), False), ([0.1] * RULE["cap"], True)]   # the real cap
    ok = True
    for rule, cs in ((dict(RULE, cap=100), cases), (RULE, cap_cases)):
        for c, want in cs:
            got, why = plateau(c, rule)[:2]
            print(("ok  " if got == want else "FAIL"), c, "->", got, why)
            ok &= got == want
    print("all ok" if ok else "SOME FAILED")
    return ok


# ------------------------------------------------------------------------------------------------------ run state
def run_name(task, method, k):
    return f"{task}_{method}_s{k}"


def read_run(d):
    """Per-iteration train / held-out success and final test of one run dir."""
    tr, te = [], []
    for i in range(100):
        p = os.path.join(d, f"iter_{i:02d}", "eval.json")
        if not os.path.exists(p):
            break
        tr.append(json.load(open(p))["summary"])
        q = os.path.join(d, f"iter_{i:02d}", "test_eval.json")
        te.append(json.load(open(q))["summary"] if os.path.exists(q) else None)
    summ = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    return tr, te, summ


def alive_pid(d):
    """PID of a live code_agent process on run dir d (its RUNNING file), else None."""
    try:
        pid = int(open(os.path.join(d, "RUNNING")).read().strip())
        os.kill(pid, 0)
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace")
        return pid if "latact.code_agent" in cmd else None
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return None


def best_iter(tr):
    if not tr:
        return None
    return max(range(len(tr)), key=lambda i: (tr[i]["success"], tr[i]["mean_return"], -i))


def log_state(log):
    """waiting_usage_limit if the last agent message in the log is a usage-limit wait."""
    if not os.path.exists(log):
        return None
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 20000))
        tail = f.read().decode(errors="replace").splitlines()
    for line in reversed(tail):
        if "usage / rate limit: waiting" in line:
            return "waiting_usage_limit"
        if line.startswith("iter ") or "[iter" in line and "library" in line:
            return None
    return None


STATUS_COLS = ["task", "method", "seed", "state", "iters_done", "last_train", "best_train", "best_iter",
               "best_heldout", "final_test", "iters_since_best_improved", "slope_last4", "stop_reason", "run_dir"]


def status_rows(runs, procs):
    rows = []
    for (task, method, k) in runs:
        d = os.path.join(ROOT, run_name(task, method, k))
        tr, te, summ = read_run(d) if os.path.isdir(d) else ([], [], {})
        s = [x["success"] for x in tr]
        _, _, since, slope = plateau(s)
        b = best_iter(tr)
        stop = open(os.path.join(d, "STOP")).read().strip() if os.path.exists(os.path.join(d, "STOP")) else ""
        p = procs.get((task, method, k))
        if "test" in summ:
            state = ("stopped_saturated" if stop.startswith("saturated") else "cap" if stop.startswith("cap")
                     or len(tr) >= RULE["cap"] else "stopped_plateau" if stop else "done")
        elif (p is not None and p.poll() is None) or alive_pid(d):
            state = log_state(os.path.join(ROOT, "logs", run_name(task, method, k) + ".log")) or "running"
        elif os.path.isdir(d):
            state = "failed" if p is not None else "incomplete"
        else:
            state = "queued"
        f = lambda x: "" if x is None else f"{x:.2f}"
        rows.append(dict(task=task, method=method, seed=k, state=state, iters_done=len(tr),
                         last_train=f(s[-1] if s else None), best_train=f(tr[b]["success"] if b is not None else None),
                         best_iter="" if b is None else b,
                         best_heldout=f((te[b] or {}).get("success") if b is not None else None),
                         final_test=f((summ.get("test") or {}).get("success")), iters_since_best_improved=since,
                         slope_last4="" if np.isnan(slope) else f"{slope:+.3f}", stop_reason=stop, run_dir=d))
    return rows


def write_status(rows):
    os.makedirs(ROOT, exist_ok=True)
    tmp = os.path.join(ROOT, "status.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, STATUS_COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(ROOT, "status.csv"))


def print_status(rows):
    cols = ["task", "method", "seed", "state", "iters_done", "last_train", "best_train", "best_iter", "best_heldout",
            "final_test", "iters_since_best_improved", "slope_last4"]
    hdr = ["task", "method", "s", "state", "iters", "last tr", "best tr", "best it", "best HO", "TEST", "since", "slope"]
    width = [max(len(h), *(len(str(r[c])) for r in rows)) for h, c in zip(hdr, cols)] if rows else [len(h) for h in hdr]
    print("  ".join(h.ljust(w) for h, w in zip(hdr, width)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, width)))
    print(f"(tr = train success on 30 episodes, HO = held-out success of the best-by-train iteration on 100 episodes, "
          f"TEST = final held-out test; {time.strftime('%H:%M:%S')})")


# ---------------------------------------------------------------------------------------------------------- launch
def command(task, method, k):
    d = os.path.join(ROOT, run_name(task, method, k))
    if os.path.exists(os.path.join(d, "config.yaml")) and os.path.isdir(os.path.join(d, "iter_00")):
        return [PY, "-m", "latact.code_agent", "--resume", d, "--set", f"loop.iterations={RULE['cap']}"]
    cfg, extra = METHODS[method]
    sets = [f"env.task={task}", f"env.seed={SEED_BASE[k]}", f"loop.iterations={RULE['cap']}", *COMMON, *extra,
            f"agent.skill_lib={lib_dir(method, k)}",
            f"logging.out_dir={d}", f"logging.labels={{method: {method}, seed: {k}}}"]
    return [PY, "-m", "latact.code_agent", "--config", cfg, "--set", *sets]


def ensure_library(libs):
    """Create each library from the seed; gate fixtures are built once and copied."""
    from latact import skill_lib

    src = None
    for lib in libs:
        skill_lib.init_lib(lib)
        if all(os.path.isdir(os.path.join(lib, "fixtures", t, "iter_01")) for t in TASKS):
            src = src or lib
    for lib in libs:
        if all(os.path.isdir(os.path.join(lib, "fixtures", t, "iter_01")) for t in TASKS):
            continue
        if src:
            shutil.copytree(os.path.join(src, "fixtures"), os.path.join(lib, "fixtures"), dirs_exist_ok=True)
        else:
            print("building the skill-library gate fixtures ...", flush=True)
            skill_lib.make_fixtures(lib, {t: "latact/configs/code_agent.yaml" for t in TASKS})
            src = lib


def launch(a):
    seeds = [int(x) for x in a.seeds.split(",")]
    tasks = a.tasks.split(",")
    methods = a.methods.split(",")
    runs = [(t, m, k) for k in seeds for t in tasks for m in methods]   # interleaved: every method of a seed first
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    ensure_library(sorted({lib_dir(m, k) for (_, m, k) in runs}))
    procs, retries, adopted = {}, {}, set()
    queue = [r for r in runs if "test" not in read_run(os.path.join(ROOT, run_name(*r)))[2]]
    print(f"{len(runs)} runs, {len(queue)} to do, {a.jobs} at a time", flush=True)
    last_status = 0
    while True:
        # cap reached while an extra iteration is already in flight (runs started with a higher loop.iterations):
        # kill the run's process group (it and its claude call), drop the partial iteration, resume -> final test
        for r in runs:
            d = os.path.join(ROOT, run_name(*r))
            pid = alive_pid(d)
            extra = os.path.join(d, f"iter_{RULE['cap']:02d}")
            if pid and os.path.isdir(extra) and len(read_run(d)[0]) >= RULE["cap"]:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGTERM)
                for _ in range(20):
                    if not alive_pid(d):
                        break
                    time.sleep(1)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)
                shutil.rmtree(extra, ignore_errors=True)
                if r not in queue:
                    queue.insert(0, r)
                print(f"{time.strftime('%H:%M:%S')} {run_name(*r)}: at the cap ({RULE['cap']}) with an extra iteration "
                      f"in flight: stopped it, resuming for the final test", flush=True)
        # plateau rule -> STOP
        for r in runs:
            d = os.path.join(ROOT, run_name(*r))
            p = procs.get(r)
            live = (p is not None and p.poll() is None) or alive_pid(d)
            if not live or os.path.exists(os.path.join(d, "STOP")):
                continue
            tr = read_run(d)[0]
            stop, why, _, _ = plateau([x["success"] for x in tr])
            if stop:
                open(os.path.join(d, "STOP"), "w").write(why + "\n")
                print(f"{time.strftime('%H:%M:%S')} {run_name(*r)}: STOP after {len(tr)} iterations ({why})", flush=True)
        # finished processes: resume the ones that ended without a final test (crash / agent errors)
        for r, p in list(procs.items()):
            if p.poll() is None:
                continue
            summ = read_run(os.path.join(ROOT, run_name(*r)))[2]
            if "test" not in summ and p.returncode is not None and r not in queue and retries.get(r, 0) < a.retries:
                retries[r] = retries.get(r, 0) + 1
                print(f"{time.strftime('%H:%M:%S')} {run_name(*r)} exited (code {p.returncode}) without a final test: "
                      f"resuming (retry {retries[r]})", flush=True)
                queue.insert(0, r)
        # start new ones
        running = [r for r, p in procs.items() if p.poll() is None]
        while queue and len(running) < a.jobs:
            r = queue.pop(0)
            if alive_pid(os.path.join(ROOT, run_name(*r))):
                adopted.add(r)
                print(f"{time.strftime('%H:%M:%S')} {run_name(*r)} is still running (pid "
                      f"{alive_pid(os.path.join(ROOT, run_name(*r)))}): watching it, not restarting", flush=True)
                continue
            log = open(os.path.join(ROOT, "logs", run_name(*r) + ".log"), "a")
            cmd = command(*r)
            log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            procs[r] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            running.append(r)
            print(f"{time.strftime('%H:%M:%S')} started {run_name(*r)}", flush=True)
            time.sleep(a.stagger)
        if time.time() - last_status > 60:
            write_status(status_rows(runs, procs))
            last_status = time.time()
        if not queue and all(p.poll() is not None for p in procs.values()) \
                and not any(alive_pid(os.path.join(ROOT, run_name(*r))) for r in adopted):
            break
        time.sleep(15)
    rows = status_rows(runs, procs)
    write_status(rows)
    print_status(rows)


def all_runs():
    found = []
    for d in sorted(glob.glob(os.path.join(ROOT, "*_s[0-9]"))):
        n = os.path.basename(d)
        task, rest = n.split("_", 1)
        method, k = rest.rsplit("_s", 1)
        found.append((task, method, int(k)))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("launch")
    p.add_argument("--seeds", default="0")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--stagger", type=float, default=20, help="seconds between starts")
    sp.add_parser("status")
    p = sp.add_parser("watch")
    p.add_argument("--every", type=float, default=30)
    sp.add_parser("test-plateau")
    a = ap.parse_args()
    if a.cmd == "launch":
        launch(a)
    elif a.cmd == "status":   # the launcher's live file if it is fresh, else computed from the run dirs
        path = os.path.join(ROOT, "status.csv")
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 180:
            print_status(list(csv.DictReader(open(path))))
        else:
            print_status(status_rows(all_runs(), {}))
    elif a.cmd == "watch":
        while True:
            os.system("clear")
            path = os.path.join(ROOT, "status.csv")
            rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
            print_status(rows)
            time.sleep(a.every)
    elif a.cmd == "test-plateau":
        sys.exit(0 if test_plateau() else 1)


if __name__ == "__main__":
    main()
