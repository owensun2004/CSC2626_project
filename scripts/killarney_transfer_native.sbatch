#!/bin/bash -l
#SBATCH --account=aip-florian7
#SBATCH --job-name=adroit-native-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/killarney-native-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp/${USER}-latact-${SLURM_JOB_ID}}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/killarney-native-warp-cache.tar -C "$XDG_CACHE_HOME"
test -f runs_gpu/transfer_h4_native_v1/monitor/KILLARNEY_SMOKE_DONE
.venv/bin/python scripts/run_transfer_suite.py --plan experiments/transfer_h4_native_v1 --mode ppo --site killarney --workers 1 --allocation-seconds 10800 --reserve-seconds 5400
