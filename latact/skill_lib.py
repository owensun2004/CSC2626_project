"""Agent-grown skill library for the coding agent (latact/code_agent.py with agent.tools = true).

Layout of a live library (created from the seed latact/agent_skills/ on first use):
  <lib>/shared/{SKILL.head.md, SKILL.md, tools/*.py, notes/*.md}       every task / method sees it
  <lib>/tasks/<task>/{SKILL.head.md, SKILL.md, tools/, notes/}          only runs of <task> see it
  <lib>/fixtures/<task>/iter_00|iter_01/                                 small rollouts to gate tools on (agents never see
                                                                         other tasks' fixtures)
  <lib>/manifest.jsonl, <lib>/VERSION, <lib>/.lock

Per LLM call (code_agent.py):
  prepare_workspace(ws, lib, task, run_dir)  -> snapshot: copies this run's rollouts + the shared and own-task scopes into
                                                the workspace, writes .claude/skills links and the sandboxed python wrapper
  merge_new(ws, lib, task, snapshot, author) -> gates the files the agent added and merges them (append-only, under a lock)

  python -m latact.skill_lib fixtures --lib runs_code/cmp/skill_lib       # build the per-task gate fixtures
  python -m latact.skill_lib index --lib runs_code/cmp/skill_lib          # regenerate the SKILL.md indexes
"""
import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_skills")
TASKS = ("relocate", "hammer", "door")
PY = sys.executable
SCOPES = ("shared", "task")
MAX_NOTE_BYTES = 4000
MAX_TOOL_BYTES = 40000


# ------------------------------------------------------------------------------------------------------- library
def init_lib(lib):
    """Create the live library from the seed (no-op if it exists)."""
    if os.path.exists(os.path.join(lib, "VERSION")):
        return
    os.makedirs(lib, exist_ok=True)
    with locked(lib):
        if os.path.exists(os.path.join(lib, "VERSION")):
            return
        shutil.copytree(os.path.join(SEED, "shared"), os.path.join(lib, "shared"), dirs_exist_ok=True)
        for t in TASKS:
            shutil.copytree(os.path.join(SEED, "tasks", t), os.path.join(lib, "tasks", t), dirs_exist_ok=True)
        open(os.path.join(lib, "VERSION"), "w").write("0")
        for t in TASKS:
            write_index(lib, t)
        write_index(lib, None)


@contextlib.contextmanager
def locked(lib):
    os.makedirs(lib, exist_ok=True)
    with open(os.path.join(lib, ".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def version(lib):
    try:
        return int(open(os.path.join(lib, "VERSION")).read().strip() or 0)
    except FileNotFoundError:
        return 0


def scope_dir(lib, scope, task):
    return os.path.join(lib, "shared") if scope == "shared" else os.path.join(lib, "tasks", task)


def first_doc_line(path):
    try:
        src = open(path).read()
    except OSError:
        return ""
    if path.endswith(".py"):
        try:
            doc = ast.get_docstring(ast.parse(src)) or ""
        except SyntaxError:
            doc = ""
    else:
        doc = src
    line = next((x.strip() for x in doc.splitlines() if x.strip()), "")
    return line.lstrip("#").strip()[:200]


def manifest(lib):
    p = os.path.join(lib, "manifest.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(x) for x in open(p) if x.strip()]


def write_index(lib, task):
    """SKILL.md = SKILL.head.md + an index of the scope's tools and notes (with their authors)."""
    d = scope_dir(lib, "shared" if task is None else "task", task)
    by_file = {m["file"]: m for m in manifest(lib) if m.get("status") == "merged"}
    rel = os.path.relpath(d, lib)
    lines = [open(os.path.join(d, "SKILL.head.md")).read().rstrip(), ""]
    scope = "shared" if task is None else "task"
    for kind in ("tools", "notes"):
        files = sorted(f for f in os.listdir(os.path.join(d, kind)) if f.endswith((".py", ".md")))
        lines.append(f"## {'Tools' if kind == 'tools' else 'Notes (lessons)'} in lib/{scope}/{kind}/ ({len(files)})")
        if not files:
            lines.append("(none yet)")
        for f in files:
            m = by_file.get(f"{rel}/{kind}/{f}")
            who = f" [added by a {m['author']['task']} / {m['author']['method']} agent]" if m else ""
            lines.append(f"- `lib/{scope}/{kind}/{f}`: {first_doc_line(os.path.join(d, kind, f))}{who}")
        lines.append("")
    open(os.path.join(d, "SKILL.md"), "w").write("\n".join(lines))


# ----------------------------------------------------------------------------------------------------- workspace
WRAPPER = """#!/bin/bash
# python for the coding agent's Bash tool: runs in a bubblewrap sandbox that sees only this workspace (rollouts/ and
# lib/ read-only, scratch/ writable) and the Python install; no network, no other files.
WS="$(cd "$(dirname "$0")/.." && pwd)"
exec bwrap --ro-bind /usr /usr --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 --ro-bind-try /bin /bin \\
  --ro-bind /etc /etc --ro-bind {pyroot} {pyroot} \\
  --ro-bind "$WS/rollouts" /ws/rollouts --ro-bind "$WS/lib" /ws/lib --bind "$WS/scratch" /ws/scratch \\
  --proc /proc --dev /dev --tmpfs /tmp --setenv MPLCONFIGDIR /tmp --setenv HOME /tmp --chdir /ws \\
  --unshare-all --die-with-parent {py} "$@"
"""


def sandbox_python_root():
    """The install prefix the sandbox must see (conda env / miniforge root)."""
    p = os.path.realpath(PY)
    root = os.path.dirname(os.path.dirname(p))            # <env>
    base = os.path.dirname(os.path.dirname(root)) if os.path.basename(os.path.dirname(root)) == "envs" else root
    return base


def _hash_tree(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = hashlib.sha1(open(p, "rb").read()).hexdigest()
    return out


def prepare_workspace(ws, lib, task, run_dir):
    """Fresh workspace for one LLM call. Returns the snapshot (lib file hashes + version) for merge_new."""
    init_lib(lib)
    os.makedirs(ws, exist_ok=True)
    for sub in ("lib", ".claude", "scratch", ".bin"):
        shutil.rmtree(os.path.join(ws, sub), ignore_errors=True)
    os.makedirs(os.path.join(ws, "scratch"))
    # this run's rollouts (copied: the agent's Read tool and the sandbox see only the workspace)
    ro = os.path.join(ws, "rollouts")
    os.makedirs(ro, exist_ok=True)
    for d in sorted(os.listdir(run_dir)):
        src = os.path.join(run_dir, d, "rollouts")
        if d.startswith("iter_") and os.path.exists(os.path.join(src, "episodes.jsonl")) \
                and not os.path.exists(os.path.join(ro, d, "episodes.jsonl")):
            shutil.copytree(src, os.path.join(ro, d), dirs_exist_ok=True)
    with locked(lib):
        shutil.copytree(os.path.join(lib, "shared"), os.path.join(ws, "lib", "shared"),
                        ignore=shutil.ignore_patterns("SKILL.head.md"))
        shutil.copytree(os.path.join(lib, "tasks", task), os.path.join(ws, "lib", "task"),
                        ignore=shutil.ignore_patterns("SKILL.head.md"))
        ver = version(lib)
    sk = os.path.join(ws, ".claude", "skills")
    os.makedirs(sk)
    os.symlink("../../lib/shared", os.path.join(sk, "shared-analysis"))
    os.symlink("../../lib/task", os.path.join(sk, f"{task}-analysis"))
    os.makedirs(os.path.join(ws, ".bin"))
    w = os.path.join(ws, ".bin", "python")
    open(w, "w").write(WRAPPER.format(pyroot=sandbox_python_root(), py=os.path.realpath(PY)))
    os.chmod(w, 0o755)
    return dict(version=ver, files=_hash_tree(os.path.join(ws, "lib")))


def agent_env(ws):
    """Environment for the claude subprocess: the sandboxed python first on PATH."""
    env = dict(os.environ)
    env["PATH"] = os.path.join(os.path.abspath(ws), ".bin") + os.pathsep + env.get("PATH", "")
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    return env


def allowed_tools():
    return ["Read(./**)", "Glob", "Grep", "Skill",
            "Edit(./lib/shared/tools/**)", "Edit(./lib/shared/notes/**)",
            "Edit(./lib/task/tools/**)", "Edit(./lib/task/notes/**)",
            "Edit(./scratch/**)",
            "Bash(python lib/shared/tools/*)", "Bash(python lib/task/tools/*)"]


# ----------------------------------------------------------------------------------------------------------- gate
BANNED = [(r"(?<![\w.])subprocess\b|os\.system|os\.popen|os\.exec|pty\b|socket\b|urllib|requests\b|http\.client",
           "no subprocesses / network"),
          (r"\.\./|\.\.\\\\|['\"]\.\.['\"]", "no '..' paths"),
          (r"['\"]/(?!/)[A-Za-z]", "no absolute paths"),
          (r"os\.(remove|unlink|rmdir)|shutil\.rmtree", "no deleting files"),
          (r"\b(eval|exec)\s*\(", "no eval / exec")]


def static_check(src):
    for pat, why in BANNED:
        if re.search(pat, src):
            return why
    try:
        compile(src, "tool.py", "exec")
    except SyntaxError as e:
        return f"syntax error: {e}"
    return None


def example_cmd(path, rel):
    """The `Example: python lib/<scope>/tools/<name>.py ...` line of the tool's docstring (path relative to ws)."""
    doc = ast.get_docstring(ast.parse(open(path).read())) or ""
    for line in doc.splitlines():
        m = re.match(r"\s*Example:\s*python\s+(\S+)(.*)$", line)
        if m:
            args = m.group(2).split()
            return [rel] + args
    return None


def run_in_ws(ws, argv, timeout=20):
    """Runs python <argv> through the workspace's sandboxed wrapper. -> (ok, output tail)."""
    try:
        p = subprocess.run([os.path.join(ws, ".bin", "python")] + argv, cwd=ws, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    out = (p.stdout + p.stderr)[-1500:]
    return p.returncode == 0, out


def fixture_ws(lib, task, tool_src_dir, tool_rel_scope):
    """A throwaway workspace whose rollouts are the task's fixture, with the candidate tool's scope copied in."""
    ws = os.path.join(lib, ".gate", f"{task}_{os.getpid()}_{time.time_ns()}")
    os.makedirs(os.path.join(ws, "scratch"))
    shutil.copytree(os.path.join(lib, "fixtures", task), os.path.join(ws, "rollouts"))
    shutil.copytree(os.path.join(lib, "shared"), os.path.join(ws, "lib", "shared"))
    shutil.copytree(os.path.join(lib, "tasks", task), os.path.join(ws, "lib", "task"))
    shutil.copytree(tool_src_dir, os.path.join(ws, "lib", tool_rel_scope, "tools"), dirs_exist_ok=True)
    os.makedirs(os.path.join(ws, ".bin"))
    w = os.path.join(ws, ".bin", "python")
    open(w, "w").write(WRAPPER.format(pyroot=sandbox_python_root(), py=os.path.realpath(PY)))
    os.chmod(w, 0o755)
    return ws


def gate_tool(lib, task, path, scope):
    """-> (status, final_scope, reason): status merged | demoted | rejected."""
    src = open(path).read()
    if len(src) > MAX_TOOL_BYTES:
        return "rejected", scope, "too large"
    why = static_check(src)
    if why:
        return "rejected", scope, why
    if not first_doc_line(path):
        return "rejected", scope, "no module docstring"
    name = os.path.basename(path)
    rel = f"lib/{scope}/tools/{name}"
    ex = example_cmd(path, rel)
    if ex is None:
        return "rejected", scope, "no 'Example: python lib/<scope>/tools/<name>.py ...' line in the docstring"
    if not os.path.isdir(os.path.join(lib, "fixtures", task)):
        return "rejected", scope, f"no fixtures for {task} (run `python -m latact.skill_lib fixtures`)"
    tmp = os.path.join(lib, ".gate", f"src_{os.getpid()}_{time.time_ns()}")
    os.makedirs(tmp)
    shutil.copy(path, tmp)

    def runs_on(t):
        ws = fixture_ws(lib, t, tmp, scope)
        try:
            ok, out = run_in_ws(ws, [f"lib/{scope}/tools/{name}", "-h"], 10)
            if not ok:
                return False, f"-h failed: {out}"
            return run_in_ws(ws, ex, 20)
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    try:
        ok, out = runs_on(task)
        if not ok:
            return "rejected", scope, f"failed on its own task's fixture: {out[-600:]}"
        if scope == "shared":
            bad = []
            for t in TASKS:
                if t != task:
                    ok_t, out_t = runs_on(t)
                    if not ok_t:
                        bad.append(f"{t}: {out_t[-300:]}")
            if bad:
                return "demoted", "task", "fails on other tasks: " + " | ".join(bad)
        return "merged", scope, ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def gate_note(path):
    src = open(path, errors="replace").read()
    if len(src.encode()) > MAX_NOTE_BYTES:
        return "rejected", f"longer than {MAX_NOTE_BYTES} bytes"
    if not src.strip():
        return "rejected", "empty"
    return "merged", ""


def _free_name(d, name):
    base, ext = os.path.splitext(name)
    k, out = 2, name
    while os.path.exists(os.path.join(d, out)):
        out = f"{base}_{k}{ext}"
        k += 1
    return out


def new_files(ws, snapshot):
    """Files the agent added under lib/{shared,task}/{tools,notes}/ (edits of existing files are ignored)."""
    out = []
    for scope in SCOPES:
        for kind in ("tools", "notes"):
            d = os.path.join(ws, "lib", scope, kind)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                rel = f"{scope}/{kind}/{f}"
                if rel in snapshot["files"] or f.startswith("."):
                    continue
                if (kind == "tools" and f.endswith(".py")) or (kind == "notes" and f.endswith(".md")):
                    out.append((scope, kind, os.path.join(d, f)))
    return out


def merge_new(ws, lib, task, snapshot, author):
    """Gate and merge everything the agent added. Returns the manifest records written."""
    recs = []
    for scope, kind, path in new_files(ws, snapshot):
        if kind == "tools":
            status, final_scope, reason = gate_tool(lib, task, path, scope)
        else:
            (status, reason), final_scope = gate_note(path), scope
        rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), author=author, kind=kind, requested_scope=scope,
                   scope=final_scope, status=status, reason=reason[:1500], name=os.path.basename(path),
                   summary=first_doc_line(path))
        with locked(lib):
            if status in ("merged", "demoted"):
                d = os.path.join(scope_dir(lib, final_scope, task), kind)
                name = _free_name(d, os.path.basename(path))
                src = open(path).read()
                if status == "demoted":   # its docstring's Example now lives under lib/task/
                    src = src.replace("lib/shared/tools/", "lib/task/tools/")
                src = src.replace(f"tools/{os.path.basename(path)}", f"tools/{name}")
                open(os.path.join(d, name), "w").write(src)
                rec["file"] = os.path.relpath(os.path.join(d, name), lib)
                rec["status"] = "merged"
                rec["demoted"] = status == "demoted"
                v = version(lib) + 1
                open(os.path.join(lib, "VERSION"), "w").write(str(v))
                rec["version"] = v
            with open(os.path.join(lib, "manifest.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["status"] == "merged":
                write_index(lib, None if final_scope == "shared" else task)
        recs.append(rec)
    return recs


# ------------------------------------------------------------------------------------------------------- fixtures
FIXTURE_POLICIES = [
    "def policy(obs, t, mem):\n    mem['phase'] = 'idle'\n    return np.zeros(N_ACT)\n",
    ("def policy(obs, t, mem):\n    mem['phase'] = 'hold' if t < 30 else 'drift'\n"
     "    q = from_action(np.zeros(N_ACT))\n    if t >= 30:\n        q = q + 0.002 * (t - 30) * (HI - LO) / 50\n"
     "    return to_action(np.clip(q, LO, HI))\n"),
]


def make_fixtures(lib, configs, episodes=3):
    """Rollouts of two trivial policies per task (iter_00, iter_01) to gate tools on."""
    import yaml

    from latact import code_agent as ca

    for task in TASKS:
        cfg = yaml.safe_load(open(configs[task]))
        cfg["env"]["task"] = task
        cfg["env"]["episode_steps"] = 120
        cfg["loop"].update(workers=min(episodes, 3), dump_rollouts=True)
        cfg["policy_api"]["grasp_rl"] = None
        _, prims, meta = ca.setup(cfg)
        for i, code in enumerate(FIXTURE_POLICIES):
            res = ca.evaluate(code, [900 + k for k in range(episodes)], cfg, prims, meta)
            ca.write_rollouts(res, os.path.join(lib, "fixtures", task, f"iter_{i:02d}"))
        print(f"fixtures for {task}: {os.path.join(lib, 'fixtures', task)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["init", "fixtures", "index"])
    ap.add_argument("--lib", default="runs_code/cmp/skill_lib")
    ap.add_argument("--config", default="latact/configs/code_agent.yaml")
    a = ap.parse_args()
    init_lib(a.lib)
    if a.cmd == "fixtures":
        make_fixtures(a.lib, {t: a.config for t in TASKS})
    elif a.cmd == "index":
        for t in TASKS:
            write_index(a.lib, t)
        write_index(a.lib, None)


if __name__ == "__main__":
    main()
