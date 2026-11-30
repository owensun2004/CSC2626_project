#!/bin/bash
# door/hammer + full-chunk queue inside a memory-capped systemd scope: if the jobs ever exceed the cap, only they
# are killed (not other users' / tmux processes). oom_score_adj=1000 also makes them the first OOM victims.
cd /home/owen/courses/csc2626/project
echo 1000 > /proc/self/oom_score_adj
exec systemd-run --user --scope -q -p MemoryMax=${MEMMAX:-16G} -p MemorySwapMax=0 bash scripts/queue_week3_dh_local.sh
