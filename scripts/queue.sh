#!/bin/bash
# Run a GPU job list (one command per line; jobs whose --out dir has DONE or CLAIM are skipped) on GPU 0, inside a
# memory-capped systemd scope so that the jobs, not other processes on the machine, are killed if RAM runs out.
#   bash scripts/queue.sh scripts/jobs/jobs_gpu_week3_dh.txt [MEMMAX=16G] >> queue.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONPATH=$PWD
echo 1000 > /proc/self/oom_score_adj
exec systemd-run --user --scope -q -p MemoryMax="${2:-16G}" -p MemorySwapMax=0 \
  python scripts/run_queue.py "$1" --gpus "${GPUS:-0}"
