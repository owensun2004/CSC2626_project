#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-hppo
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fir-hybrid-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
if [[ -f .cache/fir-warp-cache.tar ]]; then
  tar -xf .cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
fi
date -u
hostname
printf 'Assigned CUDA device: %s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version --format=csv
# Preserve Slurm's CUDA_VISIBLE_DEVICES rather than assigning physical GPU 0.
python scripts/hybrid.py array --site fir --stage "${1:?bc or ppo_all}" --index "${SLURM_ARRAY_TASK_ID:?}"
