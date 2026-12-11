#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-hpool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/fir-pool-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf .cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
date -u
hostname
printf 'Assigned CUDA devices: %s\n' "${CUDA_VISIBLE_DEVICES:?}"
python scripts/fir_pool.py --kind "${1:?allocation kind}"
