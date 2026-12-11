#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-transfer-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/transfer-h1-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
for transfer_task in relocate door hammer; do
  python -m latact.transfer_h1_all ppo --job "ppo_${transfer_task}_vae_scratch_n0_s0" --out "runs_gpu/transfer_h1_all_v1/smoke/fir_${transfer_task}" --smoke
done
python - <<'PY'
from pathlib import Path
p=Path('runs_gpu/transfer_h1_all_v1/monitor');p.mkdir(parents=True,exist_ok=True)
(p/'FIR_SMOKE_DONE').write_text('passed all three native hybrid interfaces\n')
PY
