# Learning Compact Latent Actions for Dexterous Manipulation

CSC2626 final project · Natasha Yang, Kirill Utyashev, Shengxiang Sun, Chang Liu · **Report: [`report/main.pdf`](report/main.pdf)**

We learn a compact action space from a few human demonstrations: an autoencoder is fit to demonstrated actions (or to chunks
of several actions), its decoder is frozen, and a controller acts through the low-dimensional latent instead of the 24–30 hand
joints. We study this on the four simulated ADROIT tasks (relocate, pen, door, hammer) and test it with three controllers:
PPO, a language-model coding agent, and real-robot policy search on a 7-DoF hand.

![four-task results](report/figs/fig_results.png)

- **RL in simulation:** decoding one 8-D latent into a chunk of 4 actions reaches 80% success 3× (relocate) to 5× (hammer)
  faster than full-joint PPO, ties on pen, and loses to simple action repeat on door.
- **Cross-task pretraining:** a decoder pretrained on the other tasks needs at most two target demonstrations for
  near-perfect success.
- **LLM control:** a coding agent that places the wrist and delegates grasping to a latent-space RL skill solves door and
  hammer, where the agent alone fails.

## Repository structure
```
latact/                          core package
  envs.py, mjx_env.py, demos.py    ADROIT environments on CPU and GPU (MuJoCo-Warp), demonstration processing
  action_reps.py, train_reps.py    action spaces: PCA, DCT, (chunked) VAE, sparse AE, VQ-VAE; training + held-out metrics
  ppo_jax.py, viz.py               GPU PPO through a frozen decoder; CPU-simulator evaluation and videos
  transfer*.py, pen_*.py, ...      cross-task decoder pretraining and transfer (report Sec. IV-B)
  code_agent.py, llm_agent.py,     LLM coding agent, latent-space SAC grasping skill (report Sec. IV-C)
  grasp_rl.py, sac.py, ...
scripts/                         job lists, queue runner, figure scripts (make_figures.py), validation
experiments/                     configs and command lists of the transfer experiments
runs_gpu/, reps/                 per-run learning curves, CPU evaluations and representation metrics
report/                          LaTeX source and PDF of the report
tests/                           unit tests (python -m pytest tests; 4 checks need the restored transfer artifacts)
docs/                            implementation notes, LLM-agent usage
```

## Installation
```bash
conda create -n latact_mjx python=3.11 && conda activate latact_mjx
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
```
Tested on Linux with one RTX 3090 (CUDA 12). A [uv](https://docs.astral.sh/uv/) environment (`pyproject.toml`, `uv.lock`)
is also provided; see [`docs/implementation.md`](docs/implementation.md#local-uv-environment-and-extension-checkpoints).

## Data
The original D4RL v1 human demonstrations (25 per task):
```bash
mkdir -p raw_d4rl data
for t in relocate pen door hammer; do
  wget -P raw_d4rl http://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1/${t}-human-v1.hdf5
  python -m latact.demos --task $t --src raw_d4rl/$t-human-v1.hdf5 --out data/${t}_human.npz
done
```

## Quick start
Train our chunked-VAE action space on hammer, then PPO through it, then evaluate:
```bash
python -m latact.train_reps --task hammer --demos data/hammer_human.npz --out reps/hammer --conds none --dims 8 --betas 0.001 --chunk 4 --device cpu
python -m latact.ppo_jax --task hammer --rep reps/hammer/vae_none_z8_b0.001_H4.pt --unroll 8 --total_steps 50000000 --out runs_gpu/x
python -m latact.viz evalcpu --ckpt runs_gpu/x/best.pkl --out runs_gpu/x/cpu_eval.json       # 50 CPU-simulator episodes
MUJOCO_GL=egl python -m latact.viz policy --ckpt runs_gpu/x/best.pkl --out x.mp4              # video
```
`--rep` also takes `full` (joint space), `full_H4` (raw 4-action chunks) or any decoder in `reps/`; `--repeat 4` repeats
each action 4 times; `--init_logstd` sets the exploration noise.

## Reproducing the report
**Sec. IV-A (RL in simulation, Appendix B–D).** About 300 PPO runs of 15–30 min each on one GPU:
```bash
bash scripts/train_all_reps.sh                                          # every decoder (CPU)
python scripts/make_week3_jobs.py && python scripts/make_pen_ablation_jobs.py && python scripts/make_four_task_jobs.py
for j in jobs_gpu_week1 jobs_gpu_week2 jobs_gpu_week2b jobs_gpu_week3 jobs_gpu_week3_pen jobs_gpu_week3_dh; do
  bash scripts/queue.sh scripts/jobs/$j.txt                             # runs + CPU evaluation, RAM-capped, skips finished runs
done
python scripts/make_figures.py                                          # report/figs, report/tables
```
The learning curves and evaluations of all runs are in `runs_gpu/`, so `make_figures.py` works without retraining.

**Sec. IV-B (cross-task pretraining):** see [`reproducibility/transfer/README.md`](reproducibility/transfer/README.md), which also restores the data and checkpoints
that four artifact checks in `tests/` verify (without them those four fail with a missing-file error).

**Sec. IV-C (LLM coding agent):** see [`docs/llm_agents.md`](docs/llm_agents.md).

## Checkpoints
All trained policies, decoders and processed demonstrations are on
[Hugging Face](https://huggingface.co/theOman/CSC2626_Project), with the same paths as in this repository:
`Owen_checkpoints/` (Sec. IV-A) and `Door_Hammer_checkpoints/`. For example:
```bash
hf download theOman/CSC2626_Project --include "Owen_checkpoints/*" --local-dir hf_ckpt && cp -r hf_ckpt/Owen_checkpoints/. . && rm -rf hf_ckpt
```

The transfer release (Sec. IV-B) is available at an
[immutable `Transfer_checkpoints/` snapshot](https://huggingface.co/theOman/CSC2626_Project/tree/6c30f906ca2136abdaf7db25f6f728d8e791343b/Transfer_checkpoints).
Use the [transfer restoration guide](reproducibility/transfer/README.md#install-and-restore) for its pinned revision and verification steps.

## Further documentation
- [`docs/implementation.md`](docs/implementation.md): environments, the reward sign fix, state variants, action spaces, GPU
  port, uv setup.
- [`docs/llm_agents.md`](docs/llm_agents.md): LLM agent and coding agent usage.
- [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md): week-by-week research log with every intermediate result.
