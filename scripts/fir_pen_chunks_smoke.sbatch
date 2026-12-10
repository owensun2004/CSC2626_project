#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-pen-chunks-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/pen-chunks-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
python -m latact.pen_chunk_transfer ppo --job ppo_pen_vae_scratch_H4_n2_s0 --out runs_gpu/pen_chunk_transfer_v1/smoke/fir_H4 --smoke
python -m latact.pen_chunk_transfer ppo --job ppo_pen_vae_scratch_H8_n2_s0 --out runs_gpu/pen_chunk_transfer_v1/smoke/fir_H8 --smoke
python - <<'PY'
from pathlib import Path
p=Path('runs_gpu/pen_chunk_transfer_v1/monitor');p.mkdir(parents=True,exist_ok=True)
(p/'FIR_SMOKE_DONE').write_text('passed H4 and H8\n')
PY
