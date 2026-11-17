#!/bin/bash
cd /home/owen/courses/csc2626/project
source ~/miniconda3/etc/profile.d/conda.sh && conda activate latact_mjx
export PYTHONWARNINGS=ignore XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
while kill -0 4183042 2>/dev/null; do sleep 30; done
python scripts/run_queue.py scripts/jobs_gpu_week2.txt --gpus 0 --shard 2/3
