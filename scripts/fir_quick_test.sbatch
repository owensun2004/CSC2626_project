#!/bin/bash
#SBATCH --account=rrg-florian7_gpu
#SBATCH --job-name=adroit-quick-test
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/fir-quick-test-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export XDG_CACHE_HOME="${SLURM_TMPDIR:-$PWD/.cache}/latact"
mkdir -p "$XDG_CACHE_HOME"
warp_cache="$PWD/.cache/fir-warp-cache.tar"
if [[ -f "$warp_cache" ]]; then
  tar -xf "$warp_cache" -C "$XDG_CACHE_HOME"
fi

test_out="runs_gpu/fir_quick_test/${SLURM_JOB_ID:?}"
mkdir -p "$test_out"
date -u
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

python scripts/check_setup.py --tasks door hammer --data --gpu

# Keep the production PPO batch/architecture, but use only eight updates.
python -m latact.ppo_jax --task door --obs_mode std --rep full \
  --seed 0 --init_logstd -1 --total_steps 1048576 \
  --eval_every 1048576 --eval_envs 32 --out "$test_out/door_full"

# Exercise latent BC, checkpoint loading, and PPO fine-tuning separately.
latent_rep="reps/hammer/extension_v1/vae_priv_z8_b0.001.pt"
python -m latact.ppo_jax --task hammer --obs_mode priv --rep "$latent_rep" \
  --seed 0 --bc_demos data/hammer_human.npz --bc_steps 100 \
  --bc_val_episodes 5 --demo_split_seed 0 --bc_only \
  --num_envs 64 --eval_envs 32 --out "$test_out/hammer_bc"
python -m latact.ppo_jax --task hammer --obs_mode priv --rep "$latent_rep" \
  --seed 0 --bc_checkpoint "$test_out/hammer_bc/bc.pkl" \
  --bc_val_episodes 5 --demo_split_seed 0 --init_logstd 0 \
  --total_steps 1048576 --eval_every 1048576 --eval_envs 32 \
  --out "$test_out/hammer_ppo_bc"

python scripts/summarize_quick_test.py "$test_out"
# Keep the compiled kernels for subsequent jobs; execution stays on local disk.
if [[ -d "$XDG_CACHE_HOME/warp" ]]; then
  mkdir -p .cache
  tar -cf "$warp_cache.tmp.$SLURM_JOB_ID" -C "$XDG_CACHE_HOME" warp
  mv "$warp_cache.tmp.$SLURM_JOB_ID" "$warp_cache"
fi
date -u
