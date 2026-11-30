#!/bin/bash
cd /home/owen/courses/csc2626/project
source ~/miniconda3/etc/profile.d/conda.sh && conda activate latact_mjx
export PYTHONWARNINGS=ignore PYTHONPATH=$PWD
python scripts/run_queue.py scripts/jobs_gpu_week3_pen.txt --gpus 0
