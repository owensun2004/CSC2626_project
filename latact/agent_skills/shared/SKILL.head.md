---
name: shared-analysis
description: Rollout-analysis tools and lessons shared by every task. Use it to diagnose why your policy's episodes fail (which phase, when, why) before changing the code, and to save reusable tools / lessons for later iterations and other agents.
---
# Shared rollout analysis

## Your workspace (current directory)
- `rollouts/iter_XX/`: YOUR run's training-seed episodes, one dir per finished iteration (read-only).
  - `episodes.jsonl`: one JSON line per episode: seed, success, any_success, goal_steps, ret, steps, end (why it
    ended), error (traceback or null), last_phase, and the task's per-episode statistics (the columns of the table in
    your feedback, e.g. min distances, event times).
  - `seed_<s>.npz`: the full per-step trace (every control step). Generic columns: `t`, `phase` (your mem['phase']),
    `reward`, `at_goal` (1 when the env's goal condition holds that step), `grasp_active` (GRASP in control, if you
    have GRASP), `contacts` (hand bodies touching the object), `qpos_<joint>` (all joint angles) and `cmd_<joint>`
    (the joint targets your action commanded, via from_action). Task columns: see the task skill. 3-vectors are split
    into `_x/_y/_z`. Load it with numpy: `z = np.load(path); z['d_pb']`.
- `lib/shared/`: this skill (tools + notes shared by all tasks); `lib/task/`: the skill for YOUR task only.
- `scratch/`: writable; plots go here (open a PNG with Read to look at it).

## Running tools
Only `python lib/shared/tools/<tool>.py ...` and `python lib/task/tools/<tool>.py ...` can be run (Bash); tools run
in a sandbox that sees only this workspace, with numpy and matplotlib. Start with:
  python lib/shared/tools/analyze.py summary
  python lib/shared/tools/analyze.py failures -1        # -1 = the latest iteration
  python lib/shared/tools/analyze.py phases -1
  python lib/shared/tools/analyze.py episode -1 <seed> --events
Spend your effort on the evidence that decides the next change; you do not need to run every tool.

## Growing the library (other agents and your later iterations will see what you add)
- A TOOL: when you had to write analysis code that would help again, save it as a new file
  `lib/shared/tools/<name>.py` (only if it works from the generic columns above, for any task) or
  `lib/task/tools/<name>.py` (uses your task's columns). Its module docstring must start with
  `<name>: <one-line purpose>`, then usage, and contain a line `Example: python lib/<scope>/tools/<name>.py <args>`
  that runs on `rollouts/iter_00` and `iter_01`. It must read only `rollouts/` and write only `scratch/`; no absolute
  paths, no `..`, no subprocesses or network. Make `-h` work (argparse). It is checked (shared tools on every task's
  data) before it becomes visible to others; a shared tool that fails on another task is moved to your task's scope.
- A NOTE: a short, verified lesson about how to control this robot / solve the task (not about one run's bug), as
  `lib/<scope>/notes/<topic>.md`, first line = one-sentence summary, at most ~15 lines. Task-specific lessons go in
  `lib/task/notes/`; only lessons true for any task go in shared.
- You can only add new files; existing tools / notes are read-only. To improve one, add a new version
  (e.g. `phases_v2.py`) and say in its docstring what it adds.
