---
name: door-analysis
description: Rollout columns, success criteria, task-specific tools and lessons for the door task. Use it together with shared-analysis to diagnose your door policy's failures, and to save door-specific tools / lessons.
---
# Door (unlatch and open the door): task-specific analysis

Only agents working on door see this skill (`lib/task/`). Tools here may use the door columns below.

## Task columns in rollouts/iter_XX/seed_<s>.npz
- `palm_*`, `handle_*`: world positions; `palm_minus_handle_*`; `d_palm_handle` = |palm - handle| (m)
- `latch` (handle/latch angle; unlatched when > 1.0 rad), `hinge` (door angle; open when > 1.35 rad),
  `fingers` = mean finger flexion
- success: door open (hinge > 1.35) for > 25 steps
- episodes.jsonl statistics: min_palm_handle, max_latch, unlatch_t, max_hinge, open_t, final_hinge, final_latch,
  max_contacts, grasp_t / grasp_dist / grasp_T

Example: python lib/shared/tools/analyze.py episode -1 <seed> --cols phase,d_palm_handle,latch,hinge --events
