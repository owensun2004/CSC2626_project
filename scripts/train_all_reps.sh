#!/bin/bash
# Every action representation (decoder) used in the report, from the processed demos in data/ (CPU only, ~1-2 h total).
# Writes reps/<task>/*.pt and held-out metrics reps/<task>/metrics_*.json. Limit threads when running several at once.
#   bash scripts/train_all_reps.sh
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONPATH=$PWD OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
TR="python -m latact.train_reps --device cpu"

for t in relocate pen; do
  D="--task $t --demos data/${t}_human.npz --out reps/$t"
  $TR $D --linear --conds ''                                             # PCA-k, DCT-k, k = 1..20
  $TR $D --conds none,hand,proprio,std,priv_approx,priv --betas 0.0001,0.001,0.01,0.1   # CVAE z = 2..16
  $TR $D --conds none,std --dims 8 --betas 0.001 --chunk 4               # chunked VAE (H = 4)
done

# relocate-only ablations
D="--task relocate --demos data/relocate_human.npz --out reps/relocate"
$TR $D --conds none,std --dims 8,16 --betas 0.001 --chunk 4
$TR $D --conds none,std --dims 8,16 --betas 0.001 --chunk 8
for w in 128 512 1024; do $TR $D --conds std --dims 8 --betas 0.001 --hidden $w; done
for l in 2 5; do $TR $D --conds std --dims 8 --betas 0.001 --layers $l; done
$TR $D --model sae --conds std --dims 8 --betas 0,0.0001,0.001,0.01                # sparse AE, --betas = L1 weights
for K in 512 64; do $TR $D --model vq --conds std --dims 8 --betas 0.25 --codebook $K; done   # VQ-VAE (+ _cont variant)

# door / hammer (the four-task comparison)
for t in door hammer; do
  D="--task $t --demos data/${t}_human.npz --out reps/$t --dims 8 --betas 0.001"
  $TR $D --linear --conds ''
  $TR $D --conds none,std
  $TR $D --conds none,std --chunk 4
done
