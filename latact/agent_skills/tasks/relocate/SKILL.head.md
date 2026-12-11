---
name: relocate-analysis
description: Rollout columns, success criteria, task-specific tools and lessons for the relocate task. Use it together with shared-analysis to diagnose your relocate policy's failures, and to save relocate-specific tools / lessons.
---
# Relocate (move the ball to the target): task-specific analysis

Only agents working on relocate see this skill (`lib/task/`). Tools here may use the relocate columns below.

## Task columns in rollouts/iter_XX/seed_<s>.npz
- `palm_*`, `ball_*`, `target_*`: world positions; `palm_minus_ball_*`, `palm_minus_target_*`, `ball_minus_target_*`
- `d_pb` = |palm - ball|, `d_bt` = |ball - target| (m); `fingers` = mean finger flexion (rad)
- success: the ball within the env's goal radius of the target for > 25 steps; the episode ends (failure) if the ball
  falls off the table (`end` = 'ball fell off the table')
- episodes.jsonl statistics: min_palm_ball, max_ball_z, lift_t (first step ball z > 0.06), min_ball_target,
  final_ball_target, max_contacts, first_goal_t, grasp_t / grasp_dist / grasp_T (handover to GRASP, if you have it)

Example: python lib/shared/tools/analyze.py episode -1 <seed> --cols phase,d_pb,d_bt,ball_z --events
