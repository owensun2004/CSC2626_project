# Learning Compact Latent Actions for Dexterous Manipulation

CSC2626 final project (Natasha Yang, Kirill Utyashev, Shengxiang Sun, Chang Liu). **Report: [`report/main.pdf`](report/main.pdf)**
(LaTeX source in `report/`).

PPO learns to control a 24–30-actuator ADROIT hand through a **frozen decoder learned from 25 human demonstrations**. We
compare full joints, PCA, DCT, (chunked) VAEs, sparse AEs and VQ-VAEs on relocate, pen, door and hammer. Main result: decoding
one 8-D latent into a chunk of 4 actions reaches 80% success 3× (relocate) to 5× (hammer) faster than full-joint PPO.

![four-task results](report/figs/fig_results.png)

This README documents the code base: the shared simulator / representation / PPO code (`latact/`, `scripts/`), the
four-task comparison and ablations (Shengxiang Sun) and the cross-task transfer experiments (Kirill Utyashev). The
week-by-week research log, with every intermediate result, is in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

## Transfer experiment reproducibility

The completed cross-task transfer code, per-seed results, CSV/TikZ figures and checkpoint restoration instructions are in [reproducibility/transfer/README.md](reproducibility/transfer/README.md). This release labels the historical VAE/PPO seed protocols and the reused Owen N=20 results. Checkpoint release: [immutable Hugging Face snapshot](https://huggingface.co/theOman/CSC2626_Project/tree/6c30f906ca2136abdaf7db25f6f728d8e791343b/Transfer_checkpoints) ([upload PR](https://huggingface.co/theOman/CSC2626_Project/discussions/3)). The immutable snapshot is downloadable while the owner reviews the PR.

## Repository map
| path | contents |
|---|---|
| `latact/envs.py` | CPU environments (gymnasium-robotics ADROIT) with the DAPG reward sign fix, state variants used as decoder context |
| `latact/mjx_env.py` | GPU port of all four tasks (MuJoCo-Warp / MJX), 4096 envs share one model |
| `latact/demos.py` | converts the D4RL `*-human-v1.hdf5` demos into `data/<task>_human.npz` (every state variant recomputed in the simulator) |
| `latact/action_reps.py`, `latact/train_reps.py` | PCA, DCT, CVAE, chunked CVAE, sparse AE, VQ-VAE, raw full-joint chunks; training + held-out metrics |
| `latact/ppo_jax.py` | GPU PPO through a frozen decoder (`--rep`), action chunks, `--repeat`, BC init, per-5M-step GPU evaluation |
| `latact/viz.py` | CPU-simulator evaluation (`evalcpu`), videos, latent traversals, rollout anatomy |
| `latact/validate_mjx.py`, `scripts/validate_door_hammer.py` | GPU-vs-CPU equivalence checks (report Table III) |
| `latact/ppo.py` | first-week CPU PyTorch PPO (kept for the week-1 runs; the policy loader in `viz.py` reuses its classes) |
| `latact/plots.py`, `latact/plots_week3.py`, `scripts/build_page.py` | weekly result plots used in `EXPERIMENT_LOG.md` |
| `scripts/make_figures.py` | every figure and table of the four-task comparison and ablations in the report |
| `scripts/train_all_reps.sh` | every decoder used in the report |
| `scripts/make_week3_jobs.py`, `make_pen_ablation_jobs.py`, `make_four_task_jobs.py` | job lists in `scripts/jobs/` |
| `scripts/run_queue.py`, `scripts/queue.sh` | run a job list on the GPU (skips finished runs; RAM-capped) |
| `runs_gpu/<group>/<task>/<run>/<obs>/s<seed>/` | per run: `args.json`, `train.csv` (learning curve), `cpu_eval.json`; checkpoints on Hugging Face |
| `latact/transfer*.py`, `latact/pen_*.py`, `latact/hammer_source_*.py`, `latact/temporal.py`, `latact/policy_transfer.py`, `latact/motion_distance.py` | cross-task decoder pretraining / transfer experiments and the action-coverage analysis (report Sec. IV-B, Appendix D-F); see [`reproducibility/transfer/README.md`](reproducibility/transfer/README.md) |
| `experiments/<name>_v1/` | configs and command lists of the transfer experiments |
| `tests/` | unit tests for the transfer code and the merged trainer (`python -m pytest tests`) |
| `media/slide3_curves.csv` | all learning curves of the four-task comparison in one table |

## Installation
```bash
conda create -n latact_mjx python=3.11 && conda activate latact_mjx
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
```
Tested on Linux with one RTX 3090 (CUDA 12 driver). Pen needs MuJoCo-Warp (plain MJX lacks cylinder–box collisions).

## Data
Original D4RL v1 demos (they store exact per-step qpos/qvel, unlike the Minari v2 versions):
```bash
mkdir -p raw_d4rl data
for t in relocate pen door hammer; do
  wget -P raw_d4rl http://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1/${t}-human-v1.hdf5
  python -m latact.demos --task $t --src raw_d4rl/$t-human-v1.hdf5 --out data/${t}_human.npz
done
```

## Reproducing the report
```bash
bash scripts/train_all_reps.sh                                   # 1. decoders -> reps/<task>/ (CPU)
python scripts/make_week3_jobs.py                                # 2. job lists -> scripts/jobs/
python scripts/make_pen_ablation_jobs.py
python scripts/make_four_task_jobs.py
for j in jobs_gpu_week1 jobs_gpu_week2 jobs_gpu_week2b jobs_gpu_week3 jobs_gpu_week3_pen jobs_gpu_week3_dh; do
  bash scripts/queue.sh scripts/jobs/$j.txt                      # 3. ~300 PPO runs, 15-30 min each on one RTX 3090
done                                                             #    (each job also writes cpu_eval.json)
python scripts/make_figures.py                                   # 4. report/figs, report/tables, report/stats.json
cd report && tectonic main.tex                                   # 5. PDF (any LaTeX with IEEEtran works)
```
To skip training, download the checkpoints instead (below); `make_figures.py` only needs `train.csv` / `cpu_eval.json`, which
are in the repository. Single run, e.g. our method on hammer:
```bash
python -m latact.ppo_jax --task hammer --rep reps/hammer/vae_none_z8_b0.001_H4.pt --unroll 8 --seed 0 --total_steps 50000000 --out runs_gpu/x
python -m latact.viz evalcpu --ckpt runs_gpu/x/best.pkl --out runs_gpu/x/cpu_eval.json      # 50 CPU-simulator episodes
MUJOCO_GL=egl python -m latact.viz policy --ckpt runs_gpu/x/best.pkl --out x.mp4             # video
```
`--rep` takes `full`, `full_H4` (raw 4-action chunks) or a decoder file; `--repeat 4` executes each action 4 times; chunked
decoders and `--repeat` need `--unroll 32/H` to keep the same batch size; `--init_logstd` sets the exploration noise σ.

## Checkpoints (Hugging Face)
All finished PPO checkpoints (`best.pkl`, `last.pkl`, `train.csv`, `cpu_eval.json`, `args.json`, training logs), the
week-1 CPU runs in `runs/`, every decoder in `reps/` and the processed demos in `data/` are on
https://huggingface.co/theOman/CSC2626_Project under `Owen_checkpoints/` (same paths as here below that folder). From the repo root:
`hf download theOman/CSC2626_Project --include "Owen_checkpoints/*" --local-dir hf_ckpt && cp -r hf_ckpt/Owen_checkpoints/. . && rm -rf hf_ckpt`

## Local uv environment and extension checkpoints

Use Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run these commands from the repository root:

```bash
uv sync --locked
source .venv/bin/activate
python scripts/prepare_data.py
python scripts/check_setup.py --data --train
```

`pyproject.toml` declares the dependencies and `uv.lock` pins their resolved versions.
The default environment supports simulation, CPU PPO, representation fitting, plots,
and videos; on Linux it uses CPU PyTorch. Minari is optional (`uv sync --locked --extra minari`)
because the code reads the original D4RL v1 HDF5 files directly. Those files contain
exact per-step qpos/qvel, unlike the Minari v2 versions. The download script prepares
both tasks, validates raw HDF5 arrays, and reuses existing files; use `--force` to rebuild.
Downloads and generated artifacts are ignored by Git.

For headless rendering on Linux, select a backend before starting Python:

```bash
export MUJOCO_GL=osmesa  # software rendering; needs libOSMesa.so.8 (Ubuntu: libosmesa6)
python scripts/check_setup.py --render
# On a machine with a working NVIDIA driver, MUJOCO_GL=egl is another option.
```

Fit the linear representations for both tasks before using their checkpoints:

```bash
for t in relocate pen; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m latact.train_reps \
    --task "$t" --demos "data/${t}_human.npz" --out "reps/$t" --linear --conds ''
done
```

GPU dependencies in the local uv environment: `uv sync --locked --extra gpu`.
Representation fitting uses CPU PyTorch; pass `--device cpu` when fitting VAEs.

Our Door/Hammer encoder/decoder checkpoints are in
[`Door_Hammer_checkpoints/`](https://huggingface.co/theOman/CSC2626_Project/tree/main/Door_Hammer_checkpoints),
with settings, metrics, and hashes. They are uploaded in
[PR #1](https://huggingface.co/theOman/CSC2626_Project/discussions/1), now merged.

Eight additional **unconditional action-chunking VAEs** (Door/Hammer × latent
8/16 × H=4/8) are [uploaded and verified here](https://huggingface.co/theOman/CSC2626_Project/tree/f70e6c5d393b34fd3e4efaf536ab478dc366ab73/Door_Hammer_checkpoints/reps/temporal_v1).
They include both encoder and decoder weights, adjacent training settings and
validation metrics, and a SHA256 manifest under `Door_Hammer_checkpoints/temporal_v1/`.
[PR #2](https://huggingface.co/theOman/CSC2626_Project/discussions/2) awaits the
owner's merge; the linked commit is already downloadable. These models cover
all 28 Door or 26 Hammer native actuators, rather than the shared 24-actuator
cross-task interface.

## Implementation notes
**Tasks.** `AdroitHand{Relocate,Pen,Door,Hammer}-v1`, dense DAPG reward, 200-step episodes. Success = goal achieved for >25
steps (>20 for pen) in an episode (DAPG criterion); any-step and final-step success are logged too.

**Reward sign bug in gymnasium-robotics 1.4.2.** Relocate, door and hammer reward `+0.1*||palm - object||` (moving *away* from
the ball / handle / hammer). We use the original DAPG `-0.1` on both CPU and GPU (`envs.relocate_reward`, `door_reward`,
`hammer_reward`). The CPU runs in `runs/week1/relocate` still used the buggy reward.

**State variants** (`latact/envs.py`), used as policy input (`--obs_mode`) or decoder context (`--conds`):
| name | contents | dim (reloc / pen) |
|---|---|---|
| `priv` | std obs + full MuJoCo qpos & qvel (hand + object) + log1p of 21 hand touch sensors | 132 / 126 |
| `priv_approx` | std obs + finite-difference velocity of std obs | 78 / 90 |
| `std` | standard Adroit observation | 39 / 45 |
| `proprio` | hand joint angles + goal only (no object info) | 33 / 27 |
| `hand` (decoder only) | hand joint angles (the proposal's s_r) | 30 / 24 |
| `none` (decoder only) | nothing (unconditional decoder) | 0 |

Demo states are exact: we load each stored qpos/qvel into the simulator and recompute every feature. **Gotcha:** in
`relocate-human-v1` the stored `infos/obj_pos|palm_pos|target_pos` don't match the stored observations (up to 0.48 m off); we
recover object anchor and target from the observation instead, which reproduces observations to <3 mm.

**Action representations** (`latact/action_reps.py`) are **whitened** so that z ~ N(0, I) covers the demo actions, i.e. a fresh
PPO policy explores the same region of action space whatever the representation: `full` (identity), `full_H4` (4 raw actions
per decision), `pca_k`, `dct_k` (k lowest-frequency DCT-II components across the actuator index), `vae_<cond>_z<k>_b<beta>[_H<h>]`
(CVAE, decoder `a = tanh(f(z, cond))`, `_H` = chunk length), `sae_*` (sparse AE), `vq_*` (VQ-VAE; `_cont` = no snapping).
Held-out metrics use 5 whole demo episodes: reconstruction R² and prior coverage (best of 256 decoded z ~ N(0, I) samples).

**GPU port** (`latact/mjx_env.py`). Same MjModel and actuator gains, frame skip 5, reset distributions, observations, rewards
and success as the CPU envs. Randomization that gymnasium-robotics applies by editing the model lives in the state instead: the
relocate object offset in its slide joints, the door frame and nail board as mocap bodies. PPO defaults: 4096 envs × 32-step
unroll, 4 epochs × 32 minibatches, policy/value MLP 512-256-128 (SiLU), 30–110k env steps/s. Keep `naccdmax` small (8/env) or
Warp runs out of memory inside CUDA-graph capture. GPU vs CPU (`media/validate_<task>.json`): one-step errors ~1e-7 (median),
identical open-loop demo replay success, and every reported success rate is re-measured on the CPU simulator.

**Older CPU pipeline** (week 1): `python -m latact.ppo --task relocate --rep <decoder> --out runs/x` (16 envs × 256 steps,
10 epochs, minibatch 512), batch runner `python scripts/run_queue.py scripts/jobs/jobs_week1.txt --jobs 24`.
