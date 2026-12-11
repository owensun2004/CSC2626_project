#!/bin/bash -l
#SBATCH --account=aip-florian7
#SBATCH --job-name=adroit-native-l40s-check
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/killarney-native-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp/${USER}-latact-${SLURM_JOB_ID}}/latact"
mkdir -p "$XDG_CACHE_HOME"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for attempt in {1..120}; do
    test -f logs/ENVIRONMENT_READY && break
    sleep 5
done
test -f logs/ENVIRONMENT_READY
.venv/bin/python scripts/run_killarney_native_smoke.py
mkdir -p /scratch/kutyash/CSC2626_project/.cache
tar -cf /scratch/kutyash/CSC2626_project/.cache/killarney-native-warp-cache.tar -C "$XDG_CACHE_HOME" .
