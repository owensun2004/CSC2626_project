#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-transfer-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/transfer-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
python -m latact.transfer_suite ppo --job ppo_pen_bc_pretrained_n2_s0 --out runs_gpu/transfer_suite_v1/smoke/fir_pen_bc --smoke
python -m latact.transfer_suite ppo --job ppo_pen_vae_pretrained_n2_s0 --out runs_gpu/transfer_suite_v1/smoke/fir_pen_vae --smoke
python -m latact.transfer_suite ppo --job hammer_transfer_src_relocate_s0 --out runs_gpu/transfer_suite_v1/smoke/fir_hammer_hybrid --smoke
python - <<'PY'
from pathlib import Path
p=Path('runs_gpu/transfer_suite_v1/monitor');p.mkdir(parents=True,exist_ok=True)
(p/'FIR_SMOKE_DONE').write_text('passed\n')
PY
