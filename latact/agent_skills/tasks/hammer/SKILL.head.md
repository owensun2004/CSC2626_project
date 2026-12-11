---
name: hammer-analysis
description: Rollout columns, success criteria, task-specific tools and lessons for the hammer task. Use it together with shared-analysis to diagnose your hammer policy's failures, and to save hammer-specific tools / lessons.
---
# Hammer (drive the nail with the hammer): task-specific analysis

Only agents working on hammer see this skill (`lib/task/`). Tools here may use the hammer columns below.

## Task columns in rollouts/iter_XX/seed_<s>.npz
- `palm_*`, `hammer_*` (handle body), `head_*` (hammer head), `nail_*`, `nail_goal_*`: world positions;
  `palm_minus_hammer_*`, `head_minus_nail_*`; `hammer_vel_0..5` (hammer free-joint velocity)
- `nail_depth` (nail joint; driven when > the goal), `nail_impact` (impact sensor), `d_ph` = |palm - hammer|,
  `d_hn` = |head - nail| (m), `fingers` = mean finger flexion, `hand_nail` = hand bodies touching the nail this step
- success: nail driven for > 25 steps AND the hand never touched the nail (`hand_nail_steps` == 0 in episodes.jsonl)
- episodes.jsonl statistics: nail_z, min_palm_hammer, max_hammer_z, lift_t, min_head_nail, first_impact_t,
  max_depth, first_driven_t, final_depth, max_contacts, hand_nail_steps, grasp_t / grasp_dist / grasp_T

Example: python lib/shared/tools/analyze.py episode -1 <seed> --cols phase,d_ph,d_hn,nail_depth,hand_nail --events
