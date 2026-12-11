#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=hammer-source-only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/hammer-source-only-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
test -f runs_gpu/hammer_source_only_h4_v1/monitor/FIR_SMOKE_DONE
IFS=',' read -ra transfer_devices <<< "${CUDA_VISIBLE_DEVICES:?}"
python scripts/run_transfer_suite.py --plan experiments/hammer_source_only_h4_v1 --mode ppo --site fir --workers "${#transfer_devices[@]}" --allocation-seconds 10800 --reserve-seconds 5400
