#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-temporal-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/temporal-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XDG_CACHE_HOME="${SLURM_TMPDIR:?}/latact"
mkdir -p "$XDG_CACHE_HOME"
tar -xf /scratch/kutyash/CSC2626_project/.cache/fir-warp-cache.tar -C "$XDG_CACHE_HOME"
python -m latact.temporal ppo --job hammer_full_sig0.37_direct8_s0 --out runs_gpu/temporal_v1/smoke/fir_direct8 --smoke
python -m latact.temporal ppo --job door_vae8std_repeat4_s0 --out runs_gpu/temporal_v1/smoke/fir_repeat4 --smoke
for temporal_wait in {1..60}; do
  [[ -f reps/temporal_v1/hammer/vae8none_H4/DONE ]] && break
  sleep 10
done
test -f reps/temporal_v1/hammer/vae8none_H4/DONE
python -m latact.temporal ppo --job hammer_vae8none_chunk4_s0 --out runs_gpu/temporal_v1/smoke/fir_vae_chunk4 --smoke
python - <<'PY'
from pathlib import Path
p=Path('runs_gpu/temporal_v1/monitor');p.mkdir(parents=True,exist_ok=True)
(p/'FIR_SMOKE_DONE').write_text('passed\n')
PY
