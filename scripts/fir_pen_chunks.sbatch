#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-pen-chunks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/pen-chunks-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
python scripts/run_transfer_suite.py --plan experiments/pen_chunk_transfer_v1 --mode ppo --site fir --workers 1 --allocation-seconds 10800 --reserve-seconds 5400
