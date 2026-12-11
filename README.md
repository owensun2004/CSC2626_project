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
Current experiments use dense shaped rewards and record `reward_version=dapg_dense_v1` in the run arguments.
[D4RL Door](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/hand_manipulation_suite/door_v0.py) ·
[D4RL Hammer](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/hand_manipulation_suite/hammer_v0.py)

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

## LLM agent in latent action space (`latact/llm_agent.py`)
An LLM (Claude via the Anthropic API, or Codex via `codex exec`) drives the hand by emitting latent actions z that a
frozen decoder from `reps/` turns into joint targets. Each call it gets the current camera image + proprio state,
sparsely sampled past images, a subsampled (state, z) history, its own notes from the last call, and optionally a human
demo encoded into the same latent space (in-context example). Everything is configured in `latact/configs/llm_agent.yaml`
(decoders and demos can be `hf://theOman/CSC2626_Project/...` paths).

Both agent commands use Pydantic 2 and PyYAML. The default checkpoint and demo paths also use Hugging Face Hub.
Use `uv pip` in the uv environment or `python -m pip` in the Conda environment.

```bash
uv pip install 'pydantic>=2' pyyaml huggingface-hub
uv pip install anthropic       # claude backend; credentials from ANTHROPIC_API_KEY or `ant auth login`
python -m latact.llm_agent --config latact/configs/llm_agent.yaml
python -m latact.llm_agent --set agent.backend=claude_code   # Claude subscription via `claude -p` (no API key)
python -m latact.llm_agent --set agent.backend=codex agent.model=null env.episodes=1   # Codex CLI login
python -m latact.llm_agent --set agent.backend=file    # you (or any agent) answer runs_llm/.../pending/call_XXX.answer.json
python -m latact.llm_agent --set agent.backend=zero    # z = 0 decoder-prior baseline, no LLM
```
Outputs in `runs_llm/<task>_<backend>_<time>/`: `demo/` (the in-context demo as the agent saw it, its encoded latents and a
replay video), and per episode `ep_XXX/trace.md` (Claude's summarized reasoning, observation, plan and latents for every
call), `calls.jsonl`, `rollout.npz` (per-step state, z, action, reward), `video.mp4`, `prompts/`.

## Coding agent: LLM-written policy with direct joint control (`latact/code_agent.py`)
Code as policy for Relocate and Hammer (`env.task`). The LLM writes `policy(obs, t, mem)`, which commands every
actuator directly (arm, wrist, fingers, thumb: 30 for Relocate, 26 for Hammer), with no decoder. `obs` holds the hand
joint angles and velocities, plus world positions:
- Relocate: the palm, ball and target
- Hammer: the palm, the hammer (position, rotation, head), the nail head, its goal and the nail depth

The namespace provides these helpers:
- `to_action` (joint targets -> action; it inverts the arm's 500/200 servo gains and compensates gravity)
- `palm_fk` (palm forward kinematics, for IK)
- optionally `DMP` plus `PRIMS`, primitives fit to the human demos (`latact/dmp.py`): grasp / carry for Relocate,
  reach / grasp / swing for Hammer

Task-specific parts (observations, prompt sections, statistics) are in `latact/code_tasks.py`. In Hammer, an episode
where the hand touches the nail counts as a failure (`env.require_tool`).

The code runs closed-loop in subprocesses. Its success rate, per-episode statistics, tracebacks and a trajectory
table go back to the LLM, which revises the code. The best iteration is then scored on held-out seeds.
```bash
python -m latact.code_agent --config latact/configs/code_agent.yaml                 # claude_code backend
python -m latact.code_agent --set policy_api.dmp=false                              # raw joints only (ablation)
python -m latact.code_agent --set env.task=hammer                                   # Hammer (demos: data/hammer_human.npz)
python -m latact.code_agent --eval_only runs_code/<run>/best_policy.py              # re-score a policy, no LLM
python -m latact.code_agent --resume runs_code/<run>                                # continue an interrupted run
```
Outputs go to `runs_code/<task>_<backend>_<dmp>_<time>/`:
- `summary.json`: train success per iteration, plus test success, any-step success and return
- `iter_XX/`: prompt, answer, `policy.py`, feedback, eval
- `best_policy.py`, `test_eval.json`, `videos/`

The generated code is not sandboxed: it runs in a child process with a timeout.

# Experiment log
The sections below are the week-by-week record of results (Owen = Shengxiang Sun: relocate, pen, four-task comparison;
Extension = Kirill Utyashev: door/hammer with BC initialization and cross-task transfer).

## Week 2 results (GPU PPO, 50M steps, 3 seeds; BC pilot 2 seeds)

**Owen — Relocate and Pen**

![summary](media/gpu_week2_summary.png)

**Extension — Door and Hammer** (3 seeds for both scratch and BC-initialized PPO;
bars average the last three evaluations, dots are seeds)

![Door and Hammer summary](media/extension_v1/gpu_extension_summary.png)

Curves: `media/gpu_week2_curves_{std,priv}.png`, BC pilot `media/gpu_week2_bc_curves.png`. Videos: `media/gpu_week2_relocate_*.mp4`.

Owen's original Relocate results:

| relocate success | std obs | priv obs |
|---|---|---|
| full (week 1) | 0% | 0% |
| PCA-8 | 53% | 41% |
| DCT-8 | 0% | 20% |
| VAE-8 cond=hand | 3% | 67% |
| VAE-8 cond=obs | **90%** | 5% |
| full + BC init | **100%** | – |
| PCA-8 + BC init | 11% | – |
| VAE-8 hand + BC init | 3% | – |

Pen: every action space reaches 88–100%; latents give no gain there.
Caveats: a state-conditioned VAE decoder already acts as a BC policy at z=0 (pen ~40% success at step 0),
so "VAE cond=obs" mixes "compact action space" with "demo prior". BC-init in latent space hurt (open question).
GPU→CPU transfer of all week-2 policies: success corr 0.995, mean |Δ| 2.4%.

### Learning curves — standard observations

**Owen — Relocate and Pen**

![Owen standard-observation learning curves](media/gpu_week2_curves_std.png)

**Extension — Door and Hammer**

![Door and Hammer standard-observation learning curves](media/extension_v1/gpu_extension_curves_std.png)

### Learning curves — privileged observations

**Owen — Relocate and Pen**

![Owen privileged-observation learning curves](media/gpu_week2_curves_priv.png)

**Extension — Door and Hammer**

![Door and Hammer privileged-observation learning curves](media/extension_v1/gpu_extension_curves_priv.png)

### BC initialization versus scratch PPO

**Owen — Relocate and Pen, standard observations**

![Owen BC comparison](media/gpu_week2_bc_curves.png)

**Extension — Door and Hammer, standard observations**

![Door and Hammer BC comparison with standard observations](media/extension_v1/gpu_extension_bc_curves.png)

**Extension — Door and Hammer, privileged observations**

![Door and Hammer BC comparison with privileged observations](media/extension_v1/gpu_extension_bc_curves_priv.png)

## Ablation: exploration noise vs BC init (relocate, std obs, 2 seeds) + unconditional VAE

**Owen — Relocate**

![abl](media/gpu_week2_abl_curves.png)

**Extension — Door** (matched seeds 0/1; bands show seed min/max)

![Door exploration and BC ablation](media/extension_v1/gpu_extension_abl_curves_door.png)

**Extension — Hammer** (matched seeds 0/1; bands show seed min/max)

![Hammer exploration and BC ablation](media/extension_v1/gpu_extension_abl_curves_hammer.png)

Owen's original Relocate findings:

- The BC pilot's latent "failure" was the exploration noise: latents need init σ=1.0 (PCA-8 53%→1%, VAE-8 std 90%→31% at σ=0.37);
  full joints need σ=0.37 (0% at σ=1.0 even with BC). At the right σ, BC helps: full+BC 100% vs 42%; PCA-8+BC 72% vs 53%.
- VAE-8 with an unconditioned decoder (decoder alone: 0% success) reaches 98% relocate with priv obs, 69% with std obs, 99% pen:
  the latent-space gain is not just a policy-like decoder.
Results page builder: `scripts/build_page.py` (videos + rollout anatomy per policy from `scripts/render_all.py`).

### Representation quality

**Owen — Relocate and Pen**

![Owen representation quality](media/rep_metrics.png)

**Extension — Door and Hammer** (only 8-dimensional models were trained)

![Door and Hammer representation quality](media/extension_v1/rep_metrics.png)

### Simulator validation

**Owen — Relocate and Pen**

![Owen GPU and CPU validation](media/gpu_vs_cpu.png)

**Extension — Door and Hammer** (existing simulator checks and four selected
policy-transfer spot checks)

![Door and Hammer GPU and CPU validation](media/extension_v1/gpu_vs_cpu.png)

### Latent traversals

**Owen — Relocate**

![Owen Relocate latent traversals](media/traverse_relocate.png)

**Extension — Door**

![Door latent traversals](media/extension_v1/traverse_door.png)

**Owen — Pen**

![Owen Pen latent traversals](media/traverse_pen.png)

**Extension — Hammer**

![Hammer latent traversals](media/extension_v1/traverse_hammer.png)

[Download all Door/Hammer figures and plotted data](media/extension_v1/owen_style_door_hammer.zip).

## Week 3: fair exploration-noise comparison + VAE variants, chunks, MLP size, sparse AE, action repeat, VQ-VAE (relocate, std obs, 50M steps, 3 seeds, CPU eval)
Jobs: `scripts/make_week3_jobs.py` (reuses matching earlier runs via symlinks), plots: `python -m latact.plots_week3`.
σ = initial std of PPO's Gaussian over the policy output (exploration noise), learned afterwards.

| success (%) | σ 0.2 | 0.37 | 0.6 | 1.0 | 1.6 | 2.7 |
|---|---|---|---|---|---|---|
| full joints | **96** | 48 | 0 | 0 | – | – |
| full + BC | **99** | **99** | 0 | 0 | – | – |
| PCA-8 | 1 | 3 | 21 | 55 | **67** | 65 |
| PCA-8 + BC | 4 | 19 | 45 | 77 | **92** | 89 |
| VAE-8 (cond std) | 1 | 33 | 71 | 88 | 94 | **97** |
| VAE-8 (cond std) + BC | 3 | 21 | 49 | 79 | 93 | **95** |

- Each action space needs its own σ (joints: small, latents: large). At its best σ, full joints match VAE-8 on final success.
- VAE variants at σ=1 (`media/w3_vae_variants.png`): z=2/4 fail (5–9%), z=8 88%, z=16 94%; β 1e-4/1e-3 ≈ 90%, 1e-2 29%, 0.1 3%;
  decoder input: none z16 **100%**, std z16 94%, hand 3–42%, priv 0–10%. Held-out R² (0.88–0.98) does not predict RL success.
- Action chunks (`media/w3_chunk_arch_sae.png`; `train_reps --chunk H`, PPO decides every H steps, `--unroll 32//H`):
  every z8/z16 × none/std VAE reaches 99–100% at H=4 and H=8 (H=1: 70–100%); z8-none H=4 hits ~97% by 10M steps vs ~80% at 50M for H=1.
- VAE MLP size (z8, std, one VAE per size): width 128 86%, 256 (default) 88%, 512 42%, 1024 35%; depth 2 31%, 3 88%, 5 59%.
- Sparse autoencoder (`train_reps --model sae`, z8, decoder sees std obs, L1 λ): λ 0 49%, 1e-4 23%, 1e-3 42%, 1e-2 5%
  (78% zero codes) — all well below VAE-8 (88%) despite similar held-out R² (0.91–0.94).
- Action-repeat control (`ppo_jax --repeat 4 --unroll 8`, `media/w3_repeat_vq.png`): repeating each action 4× at each space's
  best σ gives full 99% (per-step 96), PCA-8 86% (67), VAE-8 std 96% (88), VAE-8 none 94% (70) vs VAE chunks H=4 99/100%.
  Deciding less often explains most of the chunk gain; learned chunks add a little and learn ~2× faster (≈97% by 10M vs 20M).
- VQ-VAE (`train_reps --model vq --codebook K`, z8 std, commitment 0.25; R² 0.90–0.91): z snapped to nearest code K=512 9%,
  K=64 1%; same K=512 decoder with continuous z 52%; VAE-8 88%. A discrete latent explored by a Gaussian fails.

## Week 3b: all four tasks, six action spaces (slide 3; std obs, 50M steps, 3 seeds)

![slide 3 curves](presentation/figs/fig_results.png)

**All curves in one file: [`media/slide3_curves.csv`](media/slide3_curves.csv)** — columns `task, method, seed, env_steps,
eval_success, eval_return, init_sigma, final_cpu_success, run_dir` (GPU eval every ~5M steps on 256 episodes; final success
= 50-episode CPU MuJoCo eval of `best.pkl`). Checkpoints: Hugging Face `Owen_checkpoints/runs_gpu/<run_dir>/best.pkl`.

| method (`method` column) | what the policy outputs | runs |
|---|---|---|
| `full` | one raw joint action per step | relocate `week3_sigma/full_sig0.2`, pen `week1/full`, door/hammer `week3_dh/*/full` |
| `full_repeat4` | one raw action, executed 4× (`--repeat 4`) | `*/full_R4` |
| `full_chunk4` | 4 raw actions at once (`--rep full_H4`, 4×act_dim outputs) | `week3_fullchunk/*/full_H4` |
| `pca8` / `vae8` | 8-D latent → 1 action (VAE decoder sees std obs) | `pca8*`, `vae8std*` |
| `vae8_chunk4_ours` | 8-D latent → next 4 actions (unconditioned decoder) | `*/vae8none_H4` |

σ (initial policy std) = 1 everywhere except relocate, where each action space uses its tuned σ (full 0.2, PCA 1.6, VAE 2.7).

Steps to 80% success (median of 3 seeds; "–" = never):

| | relocate | pen | door | hammer |
|---|---|---|---|---|
| full | 30M | 20M | 15M | 25M |
| full, repeat ×4 | 20M | 30M | **5M** | 10M |
| full, chunk of 4 | 48M | 45M | 40M | 20M |
| PCA-8 | 38M | 25M | – | – |
| VAE-8 | 25M | 30M | 38M | 20M |
| **VAE-8 chunk of 4 (ours)** | **10M** | **20M** | 20M | **5M** |

Door and hammer here are **our own re-implementation** (not the extension_v1 runs below): same MJX stack as relocate/pen;
the randomized door frame / nail board becomes a mocap body on the GPU model so all envs share one model. DAPG dense rewards
with the same palm-distance sign fix as relocate (`envs.door_reward`, `envs.hammer_reward`). GPU↔CPU check
(`scripts/validate_door_hammer.py`, `media/validate_{door,hammer}.json`): one-step obs/reward error ≤1e-5 (median),
open-loop demo replay success identical (door 24%, hammer 32%), return correlation ≥0.999.
Demos: `python -m latact.demos --task {door,hammer} --src raw_d4rl/{door,hammer}-human-v1.hdf5 --out data/{door,hammer}_human.npz`.
Jobs: `scripts/make_four_task_jobs.py`, queue `scripts/queue.sh scripts/jobs/jobs_gpu_week3_dh.txt` (16 GB RAM cap).

## Door/Hammer experiments

The extension is generated by `scripts/prepare_experiments.py`. Its checked-in
configuration and command lists live in `experiments/extension_v1/`. It uses original
D4RL human v1 demonstrations, corrected **dense shaped rewards**, and GPU PPO.
No additional physics domain randomization is enabled in this study.

The 12 encoder/decoder checkpoints, representation-training settings, held-out
metrics, and SHA256 manifest are available in
[Hugging Face: Door/Hammer checkpoints](https://huggingface.co/theOman/CSC2626_Project/tree/main/Door_Hammer_checkpoints).
The upload is [PR #1](https://huggingface.co/theOman/CSC2626_Project/discussions/1),
now merged into `main`.

The stages are:

1. Download/convert demonstrations and validate CPU/GPU simulation.
2. Fit PCA/DCT and jointly train each VAE encoder/decoder on demonstrations.
3. Train PPO from a random policy initialization, using the frozen representations.
4. Separately train policies with BC and evaluate/save the BC-only policies.
5. Initialize PPO from those BC checkpoints and fine-tune with the same rewards.
6. Run the separate exploration-noise ablation.

Stages 3 and 4 are independent once representations are ready. BC always precedes
stage 5. Encoder/decoder weights stay frozen during BC and PPO; the policy is the
model being optimized. The `full` representation is identity and needs no fitting.
"No BC" means no **policy** BC initialization; its VAE decoder was still trained on demos.

| Setting | Main study |
|---|---|
| Tasks | Door, Hammer |
| Policy observations | `std`, `priv` |
| Action representations | Full, PCA-8, DCT-8, VAE-8 cond=`none`, `hand`, `obs` |
| Policy initialization | Random; BC followed by PPO |
| Policy seeds | 0, 1, 2 |
| PPO interaction budget | 50M steps per run (49,938,432 after batch rounding) |
| PPO batch | 4096 environments x 32 steps; 4 epochs, 32 minibatches |
| VAE | z=8, beta=0.001, 20,000 updates, representation seed 0 |
| BC | 5,000 minibatch updates; batch 512; actor mean regression |
| Initial exploration | Full: sigma=exp(-1); latent: sigma=1; subsequently learned |
| Demonstration split | Same 20 training / 5 validation episodes for representations and BC; split seed 0 |
| Success | Goal achieved for more than 25 steps per episode, following D4RL Door/Hammer |

`cond=obs` selects the policy's state variant (`std` or `priv`) for the decoder too.
For fixed-decoder state comparisons, use PCA/DCT or the hand/unconditional VAEs.
Representation checkpoints are shared across policy seeds and BC/no-BC pairs.
The historical Week 2 BC pilot used all 25 demo episodes; this extension reserves
the same five validation episodes for both representation learning and BC. Account
for that change when comparing its BC results against the historical pilot.
Full and linear representations use BC targets equal to actions and encoded actions,
respectively; VAE BC targets are encoder posterior means.

The grid has **72 PPO-from-scratch runs, 72 BC-only checkpoints, and 72 PPO-from-BC
runs**. The sigma ablation adds **32 PPO runs**: `std` observations, seeds 0/1,
Full/PCA-8/VAE-hand/VAE-obs, the opposite initial sigma, and both initialization
choices. It reuses the matching main runs and the same BC checkpoints to complete
the two-sigma comparison. Total PPO runs: **176**.

Run from the repository root:

```bash
uv sync --locked --extra gpu
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Regenerate command lists if you intentionally change the grid.
python scripts/prepare_experiments.py

# Data and representations were prepared locally; these stages are restartable.
python scripts/run_experiments.py data
python scripts/run_experiments.py validate
python scripts/run_experiments.py reps --cpu_jobs 2

# Main PPO from scratch, followed by the separate BC -> PPO branch.
python scripts/run_experiments.py ppo --gpus 0 --per_gpu 2
python scripts/run_experiments.py bc --gpus 0 --per_gpu 2
python scripts/run_experiments.py ppo_bc --gpus 0 --per_gpu 2
python scripts/run_experiments.py sigma --gpus 0 --per_gpu 2

# Or run all stages in order. This starts the full sweep:
# python scripts/run_experiments.py all --gpus 0 --per_gpu 2
```

Use `--dry-run` to inspect a stage without running it. GPU stages require passing
validation reports for both tasks, checked against simulator/demo source hashes.
PPO-from-BC also requires completed BC jobs. Output paths separate `bc/`, `ppo/`,
`ppo_bc/`, and `sigma/` under `runs_gpu/extension_v1/`.
Use `python scripts/run_experiments.py ppo --check-only` (or `bc`, `ppo_bc`, `sigma`)
to check a stage's prerequisites without launching jobs.

`--per_gpu` controls concurrent processes on each listed GPU. Every PPO process
already runs 4096 simulation environments. On the RTX 5090, four production-size
processes passed a memory-capacity test at roughly 14 GB total VRAM, but four jobs
share GPU compute. The conservative default is **two**; use four after checking
aggregate throughput on your workload. Avoid running separate launchers whose
combined concurrency exceeds the intended limit. JAX preallocation is disabled by
the queue runner; do not enable the default 75% preallocation for concurrent jobs.

Successful jobs get `DONE` and are skipped on restart. Failed jobs get `FAILED`,
release `CLAIM`, and cause a nonzero queue exit. Retry the same stage after fixing
the failure. A machine crash can leave a stale `CLAIM`; only remove one after
checking its recorded host/PID and confirming the worker is no longer running.

Useful checks and result commands:

```bash
python -m unittest discover -s tests -v
MUJOCO_GL=osmesa python scripts/check_setup.py --tasks door hammer --data --render --train
python scripts/benchmark_concurrency.py --levels 1 2 4 --jobs 4

# Measure the frozen decoder alone before attributing success to RL.
python -m latact.decoder_prior --tasks door hammer --rep_subdir extension_v1 \
  --reps full,pca8,dct8,vae8none,vae8hand,vae8std,vae8priv --jobs 4 \
  --out runs_gpu/extension_v1/decoder_prior.json

python scripts/summarize_experiments.py
python -m latact.plots curves --runs runs_gpu/extension_v1/ppo --out /tmp/extension_ppo.png
python -m latact.plots curves --runs runs_gpu/extension_v1/ppo_bc --out /tmp/extension_ppo_bc.png
python -m latact.viz evalcpu --ckpt runs_gpu/extension_v1/ppo_bc/door/full/std/s0/best.pkl \
  --out runs_gpu/extension_v1/ppo_bc/door/full/std/s0/cpu_eval.json
```

The summary reports BC-only initial success, final and late-training success,
learning-curve area, first evaluation reaching 90%, and approximate PPO runtime.
Keep CPU evaluation distinct from GPU evaluation and report variability over seeds.
BC pretraining and representation fitting are additional costs beyond the PPO timer.

Implementation details checked for this extension:

- `std` dimensions are 39 (Door) and 46 (Hammer); `priv` dimensions are 120 and 134.
- Door `hand` features use the 28 robot qpos coordinates. Slicing its standard
  observation would accidentally include the latch and omit one robot coordinate.
  Hammer uses the first 26 qpos coordinates, excluding the nail coordinate.
- Additional `proprio` variants contain robot coordinates plus the frame/board
  origin (31/29 dimensions). They are available but are not in the main grid.
- Warp caches collision transforms for world-welded geoms. Randomizing the frame
  or board updates both the batched model and those cached geom transforms.
  Validation checks geometry, features, one-step dynamics, and complete demo replay.
- The original demos' stored observations are preserved. Reconstructing them from
  qpos/qvel has small geometric differences; Hammer's clipped nail-force observation
  can differ by 1 because force history cannot be reconstructed from qpos/qvel alone.
- GPU decoder/policy matrix multiplication uses full float32 precision to match
  Torch/NumPy evaluation rather than reduced-precision TF32.
- This is PPO with optional BC initialization, not DAPG's continued demo-loss method.

## Fir quick GPU test

The Fir workspace is `/scratch/kutyash/CSC2626_project`. It contains the current
working source, Door/Hammer demonstration datasets, and the twelve frozen
representation checkpoints. Its independent `.venv` uses the locked GPU extra
and a managed Python 3.11 interpreter under `.tools/python`.

Submit from that workspace after setup completes:

```bash
cd /scratch/kutyash/CSC2626_project
mkdir -p logs
sbatch scripts/fir_quick_test.sbatch
# For a compatibility test on an H100 slice when full GPUs have a long queue:
# sbatch --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1 --cpus-per-task=2 scripts/fir_quick_test.sbatch
```

The test requests one full H100, four CPUs, 16 GB host RAM, and a 20-minute limit.
It checks both environments on CPU/GPU, trains Door/full for 1,048,576 steps,
runs 100 latent BC updates for Hammer/priv, then reloads that BC checkpoint and
trains Hammer/VAE for 1,048,576 steps. PPO keeps the production batch and network
sizes; evaluation uses 32 environments to keep this test short. These runs check
execution and throughput, not task convergence.
Throughput measured on an H100 slice must be kept separate from full-H100 timing.
Compiled Warp kernels are staged to node-local scratch and saved under
`.cache/fir-warp-cache.tar` after a successful test for reuse by later jobs.

The Slurm log is `logs/fir-quick-test-JOBID.log`; artifacts and `summary.json` are
under `runs_gpu/fir_quick_test/JOBID/`. A `DONE` marker means all artifact and
finite-metric checks passed. This script does not launch the experiment sweep.

The first Fir test, job **6231524** (2026-11-26), completed with exit code 0 on
an H100 `2g.20gb` slice in 18m10s, including cold imports and compilation.
Both 1,048,576-step PPO runs and the latent BC/checkpoint reload passed. Four
nonfatal solver iteration-limit warnings appeared during Door training; all
checked losses, evaluations, and checkpoint parameters were finite. The short
test did not establish task convergence. Logs and checkpoints are available in
the job's artifact directory on Fir and in the local workspace.

## Active local/Fir sweep

The hybrid sweep started on 2026-11-26 at 03:40 UTC, targeting approximately
15:40 UTC. `experiments/extension_v1/hybrid/manifest.json` records the split:
Door seed 0 runs locally (12 BC checkpoints and 32 PPO runs); Door seeds 1/2 and
all Hammer seeds run on Fir (60 BC checkpoints and 144 PPO runs). All within-task,
within-seed observation, representation, BC, and sigma comparisons stay together.
The generated queues are disjoint and retain the original experimental settings.

The local launcher runs two processes on GPU 0. On Fir, BC array **6239441** has
60 tasks; PPO array **6239442** has 144 tasks and depends on successful completion
of the BC array. Both have a concurrency cap of 12, with one full H100 per task.
Actual concurrency depends on Slurm allocation. BC has a 20-minute wall limit;
PPO has a one-hour limit. Main-study PPO runs precede the extra sigma runs.

`logs/hybrid-launch.json` contains process IDs, Slurm IDs, and the target finish
time. `logs/hybrid-local.log` records local queue progress. Each run includes
`runner.json` with the host, CUDA assignment, and Slurm identifiers. Completed
runs retain `DONE`; failed commands retain `FAILED` and their log.

```bash
.venv/bin/python scripts/hybrid.py status --site local
# On Fir, from /scratch/kutyash/CSC2626_project:
.venv/bin/python scripts/hybrid.py status --site fir
squeue -j 6239441,6239442
```

Independent background monitors save snapshots every three hours in
`runs_gpu/extension_v1/monitor/{local,fir}/`. A read-only SSH status stream keeps
the authenticated connection active and mirrors Fir's snapshot stream locally.
Check the timestamps: historical snapshots do not establish current job health.

The bounded `scripts/schedule_checkins.py` process uses the installed CLI's
`codex queue --thread ... --message ... --resume` command to request follow-ups
in this conversation at 06:40, 09:40, 12:40, 15:40, and 18:40 UTC. Its schedule
and delivery results are in `runs_gpu/extension_v1/monitor/checkin_schedule.json`
and `checkin_events.jsonl`. This requires the local host and Codex daemon to stay
running. When all work is done, creating `monitor/STOP_CHECKINS` under that same
extension output directory stops further scheduled follow-ups. Monitoring does
not independently change experimental hyperparameters or launch extra sweeps.

Inspect the launch record and existing processes before restarting anything.
The normal queue runner skips completed jobs, but a stale `CLAIM` must only be
cleared after confirming its original process/Slurm job is no longer active.
If a BC array task fails, resolve/retry that failure and repair the PPO array's
dependency; do not release PPO until its required BC checkpoints are complete.

### 06:40 UTC recovery and revised ownership

The first scheduled check found 24 local PPO runs complete, with no failed or
nonfinite training runs, but Fir had allocated only four short BC jobs in three
hours. The global BC-array dependency was therefore blocking every Fir PPO run.
Only pending tasks in arrays 6239441/6239442 were cancelled; their four completed
Door BC checkpoints were copied locally and retained unchanged.

The revised manifest assigns **all Door seeds locally** and **all Hammer seeds
to Fir**, 36 BC checkpoints and 88 PPO runs on each side. Original job lists and
the ownership manifest are archived in `hybrid/rebalance_0640/`. The original
local runner continues its already-loaded 32-run queue. `scripts/local_followup.py`
waits for that runner to exit before running the additional Door BC/PPO lists,
preserving two concurrent local processes. Its PPO queue orders seed 1 before
seed 2 so an entirely unstarted seed-2 block can be reassigned at a later check.

Fir now uses dependency-aware pools: array **6268065** requests at most two
single nodes with four H100s each; array **6268067** requests at most four
H100 `3g.40gb` slices. Each allocated GPU claims a unique PPO output directory,
prepares its required BC checkpoint once if missing, then runs the unchanged PPO
command. A cross-process concurrency test covers shared BC preparation and
exclusive PPO execution. All seeds, observations, rewards, step budgets, BC
updates, and representations are unchanged. Each run records its allocation kind.

Pool allocations last up to three hours and stop assigning new runs after 90
minutes, leaving a 90-minute reserve for the final run. They preserve failed
attempt logs and allow at most two execution attempts per output. Inspect Slurm
termination states as well as DONE/FAILED/CLAIM markers when recovering failures.
Do not restart the retired whole-array dependency chain.

### 09:40 UTC transfer of the unstarted Door seed-2 block

The second scheduled check found 86 PPO runs complete initially; the completed
metadata snapshot collected during the check contained 88. No failed jobs or
nonfinite recorded losses/evaluations were found. Fir had 12 active workers and
was processing work faster than the remaining local queue.

Door seed 2 was wholly unstarted, so its **24 PPO runs and 12 already-completed
BC checkpoints** were transferred to Fir. Current ownership is Door seeds 0/1
locally (24 BC, 64 PPO) and Hammer plus Door seed 2 on Fir (48 BC, 112 PPO).
Original queues and transfer lists are in `hybrid/rebalance_0940/`; all 248
original commands remain covered exactly once by the canonical site lists.

The running local queue had already read its previous job list. **24 local
redirect CLAIM files** therefore reserve the transferred outputs for Fir, so
that old queue skips them without interrupting its active jobs. Their permanent
`REDIRECT.json` records explain ownership. Do not clear those CLAIMs while the
old local queue is live unless the actual completed Fir DONE has been synced.
A regression test verifies that this reservation blocks an already-loaded queue.
The local follow-up file was also updated for any later restart.

Fir BC checkpoints were installed before its PPO list, which now prioritizes
all main-study runs before extra sigma runs. Existing pool allocations retain
their already-loaded Hammer lists; subsequent allocations read the new list,
including Door seed 2. Do not expect active allocations to reload it in place.
Completed Fir metrics (without model checkpoint files) are mirrored locally;
the complete model artifacts remain on Fir. The combined snapshot is under
`runs_gpu/extension_v1/summary_check_0940/`; filter `complete` when comparing
finished policies with partially trained runs.

### 12:40 UTC CUDA-allocation recovery

All **144 main PPO runs and 72 BC checkpoints are complete**. Their checkpoints
are backed up locally; the transfer verified 570 SHA256 hashes, and 390 stored
model files (including 15 completed sigma runs) had finite parameters. Every
completed PPO CSV checked reached 49,938,432 steps with finite loss/evaluation
metrics. The main table is
`runs_gpu/extension_v1/summary_check_1240/main_study_complete.csv`.

One slice allocation, `6268067_11` on `fc10713`, could not initialize CUDA. The
old worker continued through its queue after each startup failure; this caused
37 failed launch attempts on that allocation. Healthy workers subsequently
recovered most of them. At the scheduled check, 13 sigma launches still had a
single failed attempt and no active CLAIM. Their commands are being retried
unchanged, preserving the original failure logs and attempt counts.

New `fir_pool.py` workers first verify a JAX CUDA device and a completed GPU
computation **before claiming an experiment**, and stop that worker after its
first command failure. Regression tests cover both guards and cross-worker
exclusive execution. The unused pending tasks in full-node pool 6268065 were
retired. Retry pool **6309793** permits one four-H100 node; retry slice pool
**6310080** permits four slices. Together with at most four original slice
workers, the cap remains **12 GPU workers**. Retry requests exclude `fc10713`.

An additional one-hour Codex follow-up is scheduled for **13:47 UTC** to verify
recovery before the original 15:40 check; its independent record is
`monitor/retry_1240_schedule.json` under the extension output directory.

CPU MuJoCo spot checks of four selected best policies used 50 deterministic
episodes each: Door/full/BC/std/seed0 scored 94%; Hammer/full/BC/std/seed0,
Door/VAE-obs/no-BC/std/seed0, and Hammer/VAE-obs/no-BC/priv/seed0 scored 100%.
These are additional sampled checks, distinct from the main table's final GPU
evaluation. Reports are in `runs_gpu/extension_v1/cpu_spotcheck_1240/`.

### Completed sweep — 2026-11-26 14:17 UTC

All **72 BC checkpoints and 176 PPO runs** finished in **10 hours 37 minutes**,
ahead of the 12-hour target. The final ownership split was 24 BC + 64 PPO locally
and 48 BC + 112 PPO on Fir. The PPO total includes 144 main-study runs and 32
additional sigma runs. All CUDA-startup failures were recovered with unchanged
experiment settings. No training jobs, active claims, or unresolved output
failures remain. `monitor/STOP_CHECKINS` stops the future conversation wakeups;
the local/Fir snapshot monitors and SSH status stream have also been stopped.

All completed model files and metrics are now collected locally. Final outputs
are under `runs_gpu/extension_v1/summary/`:

- `main_study.csv` / `main_study.png`: final evaluation mean and sample SD across
  three seeds, with scratch PPO and BC → PPO kept separate.
- `bc_only.csv`: standalone BC results, before PPO fine-tuning.
- `sigma_summary.csv` / `sigma_ablation.png`: matched seeds 0 and 1, standard
  observations, initial sigma 0.368 versus 1.0. These reuse the matching main
  runs, so both settings have two seeds. Sigma is learned during PPO and
  evaluation uses deterministic actions.
- `per_seed.csv`, `sigma_paired_per_seed.csv`, and `sigma_paired_deltas.csv`:
  individual results and paired sigma differences.
- `validation.json` and `artifact_sha256.json`: completion checks and hashes.

Full + BC → PPO averages **98.6–100% final success** across both tasks and
observation variants. On Hammer, all 36 main-study BC → PPO runs reach 100%
final success across the six representations and two observation variants.
Door latent results depend strongly on representation and initialization;
observation-conditioned VAE policies are strong without BC, while BC sometimes
reduces their final success. The two-seed sigma comparison supports sigma 1.0
over 0.368 for Door VAE-obs scratch PPO (96.1% versus 0%); it does not establish
a universally best sigma across representations and tasks.

Validation checks all 248 unique original commands against the disjoint site
queues and saved arguments, corrected reward/source versions, the shared 20/5
demo split, dataset/representation hashes, finite recorded PPO losses, final
49,938,432-step evaluations, and finite parameters/observation statistics in all
424 BC/best/last checkpoint files. All 10 environment/queue/pool tests passed.
To regenerate the final tables and plots without starting training:

```bash
MPLCONFIGDIR=/tmp/extension-matplotlib .venv/bin/python scripts/finalize_extension.py
```

### Door/Hammer plots in Owen's Week 2 format

The matching plot set is in [`media/extension_v1/`](media/extension_v1/), with PNG
and vector PDF copies, the plotted CSV data, and a provenance/hash manifest:

- [Summary bars](media/extension_v1/gpu_extension_summary.png): success and
  return, std/priv bars, seed dots, and the dotted divider before BC-initialized
  policies. As in Owen's figure, each seed's value is the mean of its **last
  three evaluations**, rather than just the final evaluation in `main_study.csv`.
- Scratch learning curves: [std](media/extension_v1/gpu_extension_curves_std.png)
  and [priv](media/extension_v1/gpu_extension_curves_priv.png).
- BC versus scratch learning curves:
  [std](media/extension_v1/gpu_extension_bc_curves.png) and
  [priv](media/extension_v1/gpu_extension_bc_curves_priv.png). Both learning-curve
  sets use Owen's renderer and mean ± sample SD over three seeds.
- [Exploration × BC ablation](media/extension_v1/gpu_extension_abl_curves.png),
  also split into [Door](media/extension_v1/gpu_extension_abl_curves_door.png) and
  [Hammer](media/extension_v1/gpu_extension_abl_curves_hammer.png). Red/blue denote
  initial sigma 1.0/0.37; solid/dashed denote BC/no BC; bands show seed min/max.
  All four combinations use matched seeds 0/1. The extra hand-conditioned VAE
  panel covers the additional ablation we ran; the final panel compares
  unconditional and observation-conditioned decoders at sigma 1.0 without BC.
- [Representation quality](media/extension_v1/rep_metrics.png): the same held-out
  reconstruction R² and prior-coverage metrics. This extension trained only
  latent dimension 8 and beta 0.001, so the figure shows individual points.
- Latent traversals: [Door](media/extension_v1/traverse_door.png) and
  [Hammer](media/extension_v1/traverse_hammer.png), using Owen's renderer for
  PCA and the hand/std-conditioned VAEs. Rows vary the first four latent
  coordinates; columns add offsets from −2 to +2 to an encoded demo action.
- [GPU/CPU validation](media/extension_v1/gpu_vs_cpu.png): the recorded one-step,
  demo-replay, random-rollout, and four selected policy-transfer checks. The
  original CPU-PPO versus GPU-PPO training-curve panels require additional CPU
  training runs and are not included.

[Download all figures and plotted data](media/extension_v1/owen_style_door_hammer.zip).

The original BC study was a smaller pilot; these figures include all six
representations with and without BC for both state variants and three seeds.
The extension's 20/5 demo split and default initial sigma (full 0.368; latent 1.0)
remain as recorded in the experiment configuration. Plotting does not launch
training or additional policy evaluation; latent traversals use CPU software
rendering. To regenerate (or add `--skip-traversals` for a faster refresh):

```bash
MPLCONFIGDIR=/tmp/extension-matplotlib .venv/bin/python scripts/plot_extension.py
```

## Cross-task VAE transfer — Pen pilot

**Completed 2026-11-28 at 13:19 UTC:** all eight VAE fits and all 27 PPO runs
finished successfully, each PPO run reaching 49,938,432 executed steps.

![Pen transfer learning curves](runs_gpu/transfer_pen_v1/summary/learning_curves.png)

![Pen transfer target reconstruction and prior coverage](runs_gpu/transfer_pen_v1/summary/target_reconstruction.png)

| VAE training tasks / control | mean late PPO success | Pen reconstruction MSE |
|---|---:|---:|
| Relocate | 31.2% | 0.5346 |
| Door | 33.5% | 0.5242 |
| Hammer | 99.6% | 0.5165 |
| Relocate + Door | 32.2% | 0.5512 |
| Relocate + Hammer | 98.8% | 0.5084 |
| Door + Hammer | 92.8% | 0.4991 |
| Relocate + Door + Hammer | 84.7% | 0.4891 |
| Pen-trained VAE reference | 88.7% | 0.0219 |
| Full actions | 99.7% | — |

Success averages each seed's last three evaluations and then the three PPO
seeds; VAE training seed is fixed at 0. More source tasks did not consistently
improve control. All-three-source training gives the lowest transferred
reconstruction MSE, while Hammer-only training gives the strongest transfer
success. The Pen-trained reference's reconstruction is an in-domain validation
score; source-only models were not selected using Pen demonstrations.
Detailed [per-seed RL results](runs_gpu/transfer_pen_v1/summary/rl_per_seed.csv),
[sample efficiency](runs_gpu/transfer_pen_v1/summary/sample_efficiency.csv), and
[target reconstruction](runs_gpu/transfer_pen_v1/summary/target_reconstruction.csv)
are available as CSVs.

This study asks whether action representations learned from other tasks help a
new PPO policy learn Pen. The VAE encoder/decoder is fit on source demonstrations
and frozen; the Pen policy is trained from scratch using rewards and standard
45-dimensional observations. No policy BC is used.

The action interface is aligned by actuator name. Pen's 24 wrist/finger actuators
exist in Relocate, Door, and Hammer with matching normalized control ranges and
gears. Their additional arm actuators are omitted from VAE training. This gives
every transferred decoder exactly the complete 24-dimensional Pen action space.
Task-specific object observations are not fed to the VAE: the pilot uses an
**unconditional VAE with an 8-dimensional latent**.

| source tasks per VAE | combinations |
|---|---|
| 1 | Relocate; Door; Hammer |
| 2 | Relocate + Door; Relocate + Hammer; Door + Hammer |
| 3 | Relocate + Door + Hammer |
| controls | Pen-trained VAE; full Pen action space |

The seven source-only VAEs and Pen-trained reference each use **4,000 training
examples, 1,000 validation examples, and 20,000 VAE updates**, beta 0.001, a
256-wide/three-hidden-layer MLP, and representation seed 0. Source mixtures are
sampled equally across tasks without replacement; the total number of examples
stays fixed when adding tasks. Original datasets are split by episode with seed
0, reserving five episodes per task. Every transferred model's training and
checkpoint selection use only its named source tasks. Input row/episode IDs,
actuator mappings, and dataset hashes are recorded for checking this separation.

The offline target evaluation reconstructs actions in the five reserved Pen demo
episodes: mean action MSE, R², per-actuator/per-episode MSE, and best-of-256 prior
coverage under `z ~ N(0, I)`. It includes zero-action and source-mean-action
baselines. These target demonstrations never select a transferred checkpoint.
The Pen-trained reference follows the original in-domain validation-selection
protocol, so its reconstruction result is a validation score; the seven transfer
models are evaluated on previously unseen target data.

Each of the nine policy conditions runs **three PPO seeds for 50M requested
steps**, giving **27 PPO runs** (21 transfer, three Pen-VAE controls, three full
controls). Evaluation runs at initialization and every 1M steps. Initial sigma is
1.0 for VAEs and exp(-1) for full actions, learned during PPO; evaluation is
deterministic. Alongside final/late success and return, we record success AUC and
the first evaluation reaching 90% success, since Pen can show a ceiling effect.
The pilot holds the VAE training seed fixed; PPO-seed variation does not measure
VAE-training-seed variation.

The immutable configuration, source specifications, and queues are in
[`experiments/transfer_pen_v1/`](experiments/transfer_pen_v1/). Derived source data
are in `data/transfer_pen_v1/`, checkpoints in `reps/transfer_pen_v1/`, and RL
outputs in `runs_gpu/transfer_pen_v1/`. The local supervisor uses two CPU VAE
workers and at most two GPU PPO workers, validates CPU/GPU simulation before
PPO, checks GPU availability, and honors existing per-run DONE/CLAIM markers.

```bash
.venv/bin/python -m latact.transfer prepare
.venv/bin/python scripts/run_pen_transfer.py
```

Progress: `runs_gpu/transfer_pen_v1/monitor/status.json`. Offline metrics and plots:
`runs_gpu/transfer_pen_v1/summary/target_reconstruction.{json,csv,png,pdf}`.
PPO tables and learning curves are produced in the same summary directory when
the queue completes. To refresh completed/in-progress RL summaries:

```bash
MPLCONFIGDIR=/tmp/pen-transfer-matplotlib .venv/bin/python -m latact.transfer summarize
```

The fresh Pen preflight exposed the older GPU port's fixed target-pen orientation.
The pilot carries each goal quaternion into the GPU model and refreshes Warp's
cached target-body/geometry transforms, using full-precision matrix products.
Strict parity checks now cover geometry orientations as well as positions. All
pilot controls are trained afresh with this same simulator correction.

## Hammer transfer and few-demo adaptation — completed

**Completed 2026-11-29 at 03:40 UTC:** all **272 training jobs** finished:
125 supervised fits and 147 PPO runs, in approximately 5½ hours. The final
[validation report](runs_gpu/transfer_suite_v1/summary/validation.json) confirms
all runs complete, 49,938,432 steps per PPO run, and finite parameters in all
419 trained model files. Completed Door/Hammer and Pen-pilot results
above are unchanged. The immutable configuration, dependency graph, source
checkpoint hashes, and site ownership are in
[`experiments/transfer_suite_v1/`](experiments/transfer_suite_v1/).

### Few-demo VAE results: 2, 4, 8, and 16 demonstrations

The comparison below uses an unconditional 8D VAE. **Scratch** starts from random
weights; **pretrained** starts from a VAE trained on all three other tasks, then
fine-tunes both encoder and decoder on the selected target demonstrations.
Both methods receive 20,000 target updates and use the fixed final checkpoint.
Five complete target episodes are held out, without selecting checkpoints on
their reconstruction errors. Values are mean held-out action MSE across three
paired trials; lower is better. Both tasks' reconstruction is measured over the
24 shared wrist/finger actuators, excluding Hammer's two direct arm commands.

| Target demos | Pen: scratch | Pen: pretrained | Hammer: scratch | Hammer: pretrained |
|---:|---:|---:|---:|---:|
| 2 | 0.4066 | **0.3435** | **0.01741** | 0.01751 |
| 4 | **0.2977** | 0.3313 | **0.01507** | 0.01519 |
| 8 | **0.1925** | 0.2202 | **0.01020** | 0.01032 |
| 16 | 0.0662 | **0.0527** | **0.00759** | 0.00782 |

![Few-demo VAE reconstruction and downstream PPO results](media/transfer_suite_v1/vae_few_demo_2_16.png)

Error bars show mean ± sample SD across the three paired trials. Pretraining
has lower mean Pen reconstruction error at 2 and 16 demonstrations, but higher
error at 4 and 8; Hammer's errors are nearly identical. These results do not
show a consistent reconstruction advantage from source pretraining at the fixed
20,000-update endpoint. Earlier checkpoints behave differently, as shown below.

The bottom panels show PPO success using the frozen adapted decoders, averaged
over each seed's last three evaluations and then over seeds. **All 24 Hammer
VAE PPO runs shown score 0% success. The full-action Hammer control in this new
sweep also scores 0% across all three seeds**, so that control failure needs
investigation before attributing the result to VAE transfer. This is distinct
from the successful Hammer policies in the earlier Door/Hammer study, whose
action interface and initial exploration settings differ.

[Plotted data](media/transfer_suite_v1/vae_few_demo_2_16.csv),
[vector PDF](media/transfer_suite_v1/vae_few_demo_2_16.pdf),
[all supervised results, including 20 demos](runs_gpu/transfer_suite_v1/summary/supervised_summary.csv),
and [all PPO results](runs_gpu/transfer_suite_v1/summary/rl_summary.csv).

### VAE fine-tuning duration and overfitting

We recorded reconstruction errors at **0, 100, 500, 1,000, 2,500, 5,000,
10,000, and 20,000 supervised updates**. These are available in
[`supervised_learning.csv`](runs_gpu/transfer_suite_v1/summary/supervised_learning.csv).
Both scratch and pretrained VAEs show reconstruction overfitting: training
error keeps decreasing after held-out error reaches an early minimum and rises.
Every one of the 60 target VAE fits has higher held-out error at its final
checkpoint than at an earlier logged checkpoint.

![Pen VAE training and held-out reconstruction errors during fine-tuning](media/transfer_suite_v1/pen_vae_overfitting.png)

The top row shows held-out MSE and the bottom row training MSE, with mean ±
sample SD over three paired trials. Update 0 is omitted to show later behavior;
the update axis and training-MSE axis are logarithmic. The table below gives
the minimum **mean error over the logged checkpoints** for pretrained Pen VAEs:

| Target demos | Best logged update | Held-out MSE there | MSE at 20,000 updates |
|---:|---:|---:|---:|
| 2 | 500 | 0.2465 | 0.3435 |
| 4 | 1,000 | 0.1759 | 0.3313 |
| 8 | 1,000 | 0.0822 | 0.2202 |
| 16 | 1,000 | 0.0322 | 0.0527 |
| 20 | 2,500 | 0.0217 | 0.0446 |

At a common **1,000-update** budget, pretrained VAEs have lower mean held-out
error than scratch VAEs at all five Pen demo budgets. For eight demos, the
comparison is **0.0822 pretrained versus 0.1137 scratch**; after 20,000 updates
it reverses to **0.2202 versus 0.1925**. Thus the final-checkpoint comparison can
hide an early pretraining benefit. The three-trial results are descriptive;
the source-pretraining seed is fixed.

These minima are **retrospective diagnostics on the held-out test episodes**.
They do not replace the predefined final checkpoints: every PPO curve below
still uses the actual 20,000-update VAE. A follow-up should use a separate
validation split to select stopping time and test whether earlier stopping also
improves RL; reconstruction alone does not establish that result.

**Owen's reporting uses a different checkpoint protocol.** His
[VAE trainer](https://github.com/owensun2004/CSC2626_project/blob/9af5231/latact/train_reps.py#L57-L90)
checks validation reconstruction-plus-KL loss approximately every 250 updates
and restores the best weights after training. It does not simply return the
last update. Our original Door/Hammer representation fits, source pretraining,
and native temporal-study VAEs use that same helper; the fixed-final protocol
applies specifically to the few-demo target adaptation above. Owen publishes
selected-checkpoint reconstruction/coverage metrics, but no VAE train/validation
error trajectories or selected-update indices were found in the checked repo
and published representation files. His [unconditional Pen VAE-8 metrics](https://huggingface.co/theOman/CSC2626_Project/blob/main/Owen_checkpoints/reps/pen/metrics_none.json)
report MSE 0.0180 and R² 0.9498 at beta 0.001; these are scores on the validation
episodes used for selection, not an independent final test result. They cannot
establish whether his own training trajectory had the same U-shaped curve.

[Hammer train/held-out curves](media/transfer_suite_v1/hammer_vae_overfitting.png),
[group-level comparisons](media/transfer_suite_v1/vae_overfitting_summary.csv),
[per-trial diagnostics](media/transfer_suite_v1/vae_overfitting_per_seed.csv),
and [Pen vector PDF](media/transfer_suite_v1/pen_vae_overfitting.pdf).
Regenerate with `python scripts/analyze_vae_overfitting.py`.

### Pen PPO learning curves over training

Each panel fixes the number of target demonstrations at **2, 4, 8, 16, or 20**.
The curves below compare a VAE trained from scratch on those demonstrations
with a source-pretrained VAE adapted on the same demonstrations. After 20,000
supervised updates, the decoder is frozen and a fresh latent-action PPO policy
is trained. Neither VAE condition uses policy BC initialization.

![Pen PPO success over training: scratch versus pretrained VAE action spaces](media/transfer_suite_v1/pen_vae_learning_curves.png)

The x-axis is **environment interactions**, from the initial evaluation at step
0 through 49,938,432 executed steps. Lines show mean deterministic evaluation
success over three paired trials; shaded bands show sample standard deviation.
Each evaluation uses 256 episodes. Curves use the recorded evaluation points
without smoothing or interpolation. The VAE comparison covers 30 completed
PPO runs; source pretraining excludes Pen and uses a fixed source-training seed.

The same panels with **BC-initialized native-action PPO** included are below.
Solid lines are VAE action spaces; dashed lines are BC actor initialization.
Native-action BC policies start with sigma 0.2, and latent-action policies with
sigma 1.0; both scales are learned during PPO, while evaluation is deterministic.

![Pen PPO success over training: BC initialization and VAE action spaces](media/transfer_suite_v1/pen_bc_vae_learning_curves.png)

[Evaluation-return curves](media/transfer_suite_v1/pen_vae_return_curves.png),
[VAE success vector PDF](media/transfer_suite_v1/pen_vae_learning_curves.pdf),
[BC/VAE comparison vector PDF](media/transfer_suite_v1/pen_bc_vae_learning_curves.pdf),
[all 60 runs' plotted evaluations](media/transfer_suite_v1/pen_ppo_learning_curves.csv),
and [plot settings and source hashes](media/transfer_suite_v1/pen_learning_manifest.json).
Regenerate from the saved metrics with
`python scripts/plot_pen_learning.py`; this does not launch training or new evaluations.

### Zero-demo random VAE control — complete

The existing **scratch** condition still trains its VAE on target demonstrations.
A separate [zero-demo control](experiments/random_vae_pen_v1/) constructs three
random unconditional 8D Pen VAEs (256×3, representation seeds 0/1/2) and freezes
them with **zero supervised updates and no demo-derived normalization**. Only
the PPO actor, critic, and exploration scales are trained; the encoder is used
for offline reconstruction metrics only. Initializations exactly reproduce the
step-0 scratch reconstruction errors above.

The random models' held-out Pen reconstruction MSE is **0.8409 ± 0.0236** across
three seeds. Measuring these errors uses the five test episodes without fitting
or selecting weights. [Per-seed reconstruction and prior coverage](runs_gpu/random_vae_pen_v1/summary/random_reconstruction.csv)
are saved separately. Three 50M-step PPO runs use standard observations, sigma
1.0, and no BC, matching the few-demo latent-action PPO settings.

All three PPO runs completed on November 29. Mean last-three-evaluation GPU
success is **66.5% ± 21.6% seed SD** (individual seeds: 91.4%, 52.2%, 56.0%).
This measures trained PPO policies acting through fixed random decoders;
the initial policies scored only 0–0.4%.

An [independent audit](runs_gpu/random_vae_pen_v1/summary/random_decoder_audit.json)
verified that every encoder/decoder tensor still exactly matches its original
seeded random initialization, and its checkpoint SHA256 is unchanged. PPO's
optimizer parameters contain only `pi`, `v`, and `logstd`, with no decoder
weights. CPU MuJoCo evaluation of the **final PPO checkpoints**, using 50
episodes per seed and matched reset seeds 50,000–50,049, gives:

| Seed | Final GPU SR | Trained PPO, CPU SR | Constant latent z=0, CPU SR | Fresh iid Gaussian latents, CPU SR |
|---:|---:|---:|---:|---:|
| 0 | 93.0% | 96% | 0% | 0% |
| 1 | 55.5% | 66% | 0% | 6% |
| 2 | 57.0% | 66% | 0% | 2% |

The CPU scores use different evaluation episodes and the final checkpoint;
they do not replace the GPU last-three-evaluation metric. All controls use the
same frozen decoder for each seed. Constant and iid latent inputs mostly fail;
the learned state-dependent choice of latent action produces useful control.
Although untrained, the decoder is a fixed continuous nonlinear mapping from
eight latent coordinates to 24 bounded actuator commands. Random weights do
not make the output independent of the latent input. This result shows that a
useful policy can be learned within that random action family after 50M Pen
interactions, despite poor demonstration reconstruction.

Reproduce the weight checks and 450 CPU episodes with
`python scripts/audit_random_vae.py --episodes 50`. No fitting occurs in this audit.

### Study design and training settings

- **Hammer source-task study:** all seven nonempty combinations of
  Relocate/Pen/Door, a Hammer-trained VAE reference, and full actions, with
  three PPO seeds: **27 PPO runs**. Existing source VAEs are reused by
  actual source-task identity; only three new mixtures need fitting.
- **Paired demo-efficiency study:** Pen and Hammer, **2/4/8/16/20** target
  episodes, three nested-subset/training seeds, four methods: scratch BC,
  source-pretrained BC, scratch VAE, and source-pretrained VAE. This gives
  **120 target fits and 120 PPO runs**. Pretraining pools all three other tasks.
  Two source BC fits bring the supervised total to **125**.

Every task has 25 human demonstrations. The fixed split reserves five complete
held-out episodes (split seed 0); each trial permutes the other 20 with seed
`1000 + trial`, taking nested prefixes. The same target subsets and minibatch
sequences are paired across scratch/pretrained methods. Source pretraining uses
seed 0. The three trial seeds measure subset/adaptation/PPO variation, not
variation across independent source-pretraining seeds.

VAEs are unconditional, z=8, beta=0.001, 256-wide with three hidden layers.
Source mixtures use 4,000 train and 1,000 source-validation frames, balanced
across tasks. Newly fit source VAEs follow the pilot's 20,000-update/source-ELBO
selection protocol. For target adaptation, **both encoder and decoder** are
trained for 20,000 updates; the fixed final checkpoint is used, without target
held-out selection or early stopping. The same fixed 20,000-update budget is
used for scratch/pretrained target BC. Target VAE AdamW has weight decay 1e-4;
BC uses Adam; both use lr 1e-3, batch 256, and cosine decay. Source BC uses
5,000 updates, batch 512. Prespecified learning traces record held-out errors
at updates 0/100/500/1000/2500/5000/10000/20000; these never select target models.

The 24 common wrist/finger commands are aligned by actuator name and shared
control ranges. Pen uses all 24 decoded commands. Hammer policies emit eight
latent values plus **two direct arm values**, scattered into native action
order. The frozen VAE decodes only the shared 24 commands; its arm outputs are
learned through PPO. Full-action BC learns every native actuator, including
Hammer's arm. VAE reconstruction and BC prediction MSE therefore measure
different models/action scopes and are plotted separately.

Cross-task BC pretraining maps 24 shared joint positions to 24 shared actions
with a 512-256-128 SiLU actor. Joint inputs use fixed physical-range statistics,
shared across tasks. Expansion copies the matching first-layer columns, hidden
layers, and shared output rows into a target actor. Added observation columns
and arm output rows start at zero, preserving the source hand policy exactly.
Target object-feature statistics use only the selected training demonstrations.
After target BC, PPO copies the actor and its observation statistics, initializes
a fresh critic, and initializes exploration separately. No source object/goal
state is presented as if it were a target state.

All PPO runs use standard observations, corrected dense DAPG rewards, 50M
requested steps (49,938,432 executed), 4096 environments × 32 steps, four epochs,
32 minibatches, lr 3e-4, and evaluation every 1M steps on 256 deterministic
200-step episodes. Initial sigma is **0.2 for full actions and direct arms; 1.0
for latent outputs**, then learned. These differ from the older Pen pilot's
full-action sigma exp(-1). This study does not include additional sigma sweeps,
16-dimensional VAEs, or zero-target BC controls.

Eight CPU workers fit supervised models locally. Two local GPU workers ran the
27 Hammer-transfer policies; Fir ran the 120 demo-efficiency policies with a
cap of eight H100 slices plus four full H100s. Explicit site ownership and
exclusive claims prevent duplicate runs. Source/target checkpoints are uploaded
before their DONE markers; dependent policies wait for those markers. Both
simulators pass strict CPU/GPU checks, and separate short GPU tests validate
hybrid actions and BC actor initialization before the production queues.

Completion records: `runs_gpu/transfer_suite_v1/monitor/status.json` and
`logs/transfer-suite-launch.json`. Final tables and plots are under
`runs_gpu/transfer_suite_v1/summary/`, including reconstruction, BC prediction,
PPO success, success AUC, and first-90%-success tables. Fir policy artifacts are
collected locally, unused Fir allocations were retired, and
`monitor/STOP_CHECKINS` records completion.

Hammer's frozen-core [held-out reconstruction and prior coverage](runs_gpu/transfer_suite_v1/summary/hammer_target_reconstruction.csv)
are recorded over the 24 shared hand actuators, with per-actuator and per-episode
errors in the companion JSON. The Hammer-trained reference is an in-domain
validation score. Additional completed figures include
[Hammer transfer curves](runs_gpu/transfer_suite_v1/summary/hammer_transfer_learning_curves.png),
[VAE adaptation traces](runs_gpu/transfer_suite_v1/summary/vae_adaptation_learning.png),
and [BC adaptation traces](runs_gpu/transfer_suite_v1/summary/bc_adaptation_learning.png).

## Door/Hammer temporal action ablation — running

`temporal_v1` extends Owen's Relocate chunking/repeat experiments to **Door and
Hammer**, and adds the requested **direct full-action sequence** control. This
is an in-domain temporal-control study, separate from the cross-task/few-demo
transfer study above. All VAEs decode **every native actuator** (Door 28, Hammer
26), including the arm. No policy BC initialization is used.

The [immutable plan and dependency graph](experiments/temporal_v1/) contain
**156 PPO runs and 20 new VAE fits**, with three PPO seeds per condition:

| Control | Conditions | PPO runs across both tasks |
|---|---|---:|
| One action per step | Full actions; PCA-8; VAE z=8/16, cond=none/std | 48 |
| Repeat the same action four times | Full actions; PCA-8; VAE-8 none/std | 36 |
| Learned sequences of 4 or 8 actions | VAE z=8/16, cond=none/std | 48 |
| Direct sequences of 4 or 8 actions | Full native commands, no learned decoder | 24 |

Full-action controls use **both sigma 0.2 and exp(-1) ≈ 0.368**, matched across
per-step, repeat, and direct-sequence conditions. PCA uses **both sigma 1 and
1.6**, matched between per-step and repeat. VAE policy outputs start at sigma
1.0. These are subsequently learned Gaussian scales. This preserves Owen's
settings as comparisons while retaining the earlier successful Door/Hammer
full-action exploration setting. All H=1 PPO controls are run afresh with the
same current implementation, including the sigma 0.368 baseline.

For a direct H=4 sequence, the policy outputs **112 values for Door or 104 for
Hammer**, reshaped to four different native command vectors. H=8 outputs 224 or
208 values. These commands are executed in time order before the next policy
query; they are not repeated copies. A `FullChunkRep` identity representation
implements this control without fitting any decoder.

New VAEs cover all H=4/8 × z=8/16 × none/std combinations, plus H=1 z=16 models:
20 fits. The four existing z=8 H=1 VAEs and two PCA models are reused by verified
checkpoint hash. Representation fitting uses the same 20/5 whole-episode split,
representation seed 0, 20,000 updates, beta 0.001, and 256×3 ELU/LayerNorm model
as before. Demonstration windows never cross episode boundaries; their final
commands are padded at the episode end. The conditioning state is the state at
the start of the window. Reconstruction loss sums over all H actions with beta
unchanged, matching Owen's implementation.

Every PPO run requests **50M physical environment steps** (49,938,432 executed),
4096 environments, four epochs, 32 minibatches, lr 3e-4, a 512-256-128 SiLU
actor/critic, corrected dense DAPG rewards, and standard observations. Unroll is
32/H policy decisions, so every update covers **131,072 physical steps**. The
number of decision transitions per update decreases by H. Rewards within a
chunk are discounted at gamma=0.99 per physical step; the decision discount is
0.99^H. GAE lambda remains 0.95 per decision, as in Owen's code. All temporal
variants at a given H share this treatment.

The primary success measure follows Owen's Week 3 reporting: the best GPU
checkpoint evaluated deterministically for **50 CPU MuJoCo episodes**, with
seeds starting at 50,000. Final and last-three GPU evaluation success, return,
learning curves, and AUC are reported separately. GPU evaluation uses 256
200-step episodes every 5M steps. Neither evaluation injects action noise.

Strict simulator parity checks pass for both tasks. CPU tests and short GPU
runs verify distinct native commands, H=4/8 execution, reward accumulation,
physical-step budgets, and CPU checkpoint evaluation. Eight local CPU workers
fit VAEs. Two local GPU workers run the 24 full-action sigma 0.368 controls; Fir
runs the other 132 policies, capped at eight H100 slices plus four full H100s.
Fir production allocations depend on successful direct-sequence, repeat, and
learned-chunk smoke tests. Site ownership and exclusive claims prevent duplicate
experiments; model files arrive before their prerequisite DONE markers.

Progress: `logs/temporal-launch.json` and
`runs_gpu/temporal_v1/monitor/status.json`. The monitor streams completed VAEs to
Fir, mirrors metrics, refreshes summaries under `runs_gpu/temporal_v1/summary/`,
collects the final policy files, validates all runs, retires unused allocations,
and writes `monitor/STOP_CHECKINS` on completion. Experiment source hashes and a
local source snapshot are preserved before the production launch.

### Door success rate over environment steps — preliminary seed 0

These curves show **all completed Door seed-0 runs**, with no seed averaging or
smoothing. The other two seeds remain pending or running in the overall study.
Each point is success over 256 deterministic GPU evaluation episodes, including
the initial evaluation at step 0. The x-axis counts physical environment steps,
including every action inside a chunk or repeat. These training curves use GPU
evaluation SR; they differ from the best-checkpoint, 50-episode CPU scores above.

![Door full-action success rate over physical environment steps, seed 0](media/temporal_v1/door_full_actions_sr_s0.png)

Both full-action exploration initializations are shown. A sequence directly
outputs four or eight distinct native action vectors; repeat holds one action
for four physical steps. At sigma 0.368, repeat reaches 90% SR at the evaluation
near **15M steps**, versus **40M** for the single-action baseline.

![Door VAE success rate over physical environment steps, seed 0](media/temporal_v1/door_vae_sr_s0.png)

The VAE panels compare latent dimensions 8/16 and unconditional/state-conditioned
decoders. The grey dashed reference in every panel is the same single-action
full-action policy at initial sigma 0.368. VAE latent sigma starts at 1.0.
Unconditional VAE-16 with H=8 first reaches 90% near **10M steps**;
state-conditioned VAE-8 with H=4 reaches it near **15M**. Thus several learned
chunks and the simple full-action repeat control learn substantially earlier
than the single-action full baseline in this seed. The remaining seeds are
needed to assess consistency.

| Door condition | First observed SR ≥90% (million physical steps) |
|---|---:|
| Full actions, single action, sigma 0.368 | 40.1 |
| Full actions, repeat ×4, sigma 0.368 | 15.1 |
| Full actions, direct sequence of 8, sigma 0.368 | 30.0 |
| Unconditional VAE-16, learned chunk of 8 | 10.1 |
| State-conditioned VAE-8, learned chunk of 4 | 15.1 |

Thresholds are the first recorded crossing, not interpolated or guaranteed
sustained; evaluations are approximately 5M steps apart. Regenerate with
`python scripts/plot_door_temporal.py --seed 0`.
[Raw plotted evaluations](media/temporal_v1/door_sr_curves_s0.csv),
[all sample-efficiency measurements](media/temporal_v1/door_sample_efficiency_s0.csv),
[source hashes and plotting metadata](media/temporal_v1/door_sr_manifest_s0.json),
and vector PDFs: [full actions](media/temporal_v1/door_full_actions_sr_s0.pdf),
[VAEs](media/temporal_v1/door_vae_sr_s0.pdf).

## Pen VAE checkpoint-selection rerun — complete

The [Pen-only correction study](experiments/pen_vae_selection_v1/) reruns
**30 VAE fits and 30 PPO policies**: scratch versus pretrained initialization,
2/4/8/16/20 target training demonstrations, and three seeds. The pretrained
initialization is the existing unconditional 8D VAE trained on Relocate, Door,
and Hammer. The 30 completed Pen BC policies are reused; Hammer adaptation is
not rerun.

Both initialization conditions now call **`latact.train_reps.train_vae`**, the
same trainer used for Owen's representations, our source pretraining, and the
native action-chunking study. Each fit uses the full 20,000-update budget,
AdamW (learning rate 0.001, weight decay 0.0001), cosine decay, batch size 256,
reconstruction-sum loss plus 0.001 × KL, and 256×3 ELU/LayerNorm networks.
Validation ELBO is checked at updates 1, 251, 501, …, 19,751, and 20,000;
**the lowest-validation-ELBO checkpoint is restored**, with its update recorded.
This is per-run checkpoint selection, not a uniform 1,000-update cutoff.
Training and validation posterior-mean reconstruction curves are also recorded.

The exact nested training subsets and source checkpoint are reused from
`transfer_suite_v1`. The five former held-out test episodes are explicitly
**validation episodes used for selection** in this new study. Demo budgets
count training episodes and exclude those five validation episodes. Reported
reconstruction errors are validation scores, not independent test estimates.
The earlier fixed-final results and their original test protocol remain intact.
The PPO comparison retains standard observations, a frozen unconditional 8D
decoder, initial latent sigma 1.0, no policy BC, and 50M requested physical
steps per run (49,938,432 executed).

All **30 VAE fits and 30 PPO runs completed** on November 30 at 02:43 UTC.
Ten policies ran locally and twenty on Fir; all model files were collected and
passed the [completion audit](runs_gpu/pen_vae_selection_v1/summary/validation.json).
Completion records are in `logs/pen-vae-selection-launch.json` and
`runs_gpu/pen_vae_selection_v1/monitor/status.json`. Results include
[reconstruction summaries](runs_gpu/pen_vae_selection_v1/summary/vae_summary.csv),
[training curves](runs_gpu/pen_vae_selection_v1/summary/vae_learning.png), and
[PPO summaries](runs_gpu/pen_vae_selection_v1/summary/rl_summary.csv).
The random VAE remains an intentional untrained control with zero supervised updates.

### H=1 success versus target training demonstrations, including zero

![Pen H=1 transfer: PPO success versus target training demonstrations, including frozen zero-demo controls](media/pen_vae_selection_v1/pen_h1_sr_vs_demos.png)

Each point is mean ± sample SD across **three trials**, using each PPO run's
last three deterministic GPU evaluation success rates after 49,938,432 physical
steps. All VAEs are unconditional, latent dimension 8, and act one physical
step at a time. PPO starts fresh without policy BC initialization.

The horizontal dashed line is **raw full-action PPO** with no demonstrations
or BC: **99.8% ± 0.3% from Owen's Week 1 Pen runs**, over three seeds. It does
not depend on the VAE demo budget. Its faint band shows seed SD. Both this
baseline's native-action sigma and the VAE latent sigma start at 1.0.

The orange zero-demo point (**84.7% ± 18.0**) comes from the earlier source-only
Pen pilot, using the same unchanged Relocate+Door+Hammer source checkpoint that
initializes the positive-budget adaptation runs. Its PPO hyperparameters match
the new runs. The blue zero-demo point (**66.5% ± 21.6**) is the separately run
frozen random-decoder control. At positive budgets, both initialization
conditions fit on the indicated Pen training episodes and use **five additional
Pen validation episodes** for checkpoint selection; no Pen validation selection
occurs at zero demos. These points therefore count training demonstrations,
rather than all target demonstrations accessed.

| Pen training demos | Random initialization → target VAE | Source-pretrained VAE → adapted |
|---:|---:|---:|
| 0 (frozen controls) | 66.5% ± 21.6 | 84.7% ± 18.0 |
| 2 | 47.6% ± 27.4 | 99.0% ± 1.6 |
| 4 | 90.2% ± 8.4 | 98.8% ± 1.9 |
| 8 | 96.3% ± 4.8 | 99.4% ± 0.4 |
| 16 | 94.9% ± 5.8 | 99.5% ± 0.6 |
| 20 | 98.7% ± 0.3 | 98.5% ± 0.3 |

Source pretraining gives near-perfect PPO with two target training episodes;
scratch fitting generally catches up as the training budget grows. The drop
from the random frozen control to two-demo scratch fitting is visible and is
not omitted. Three trials provide descriptive evidence; source pretraining
uses one fixed source-model seed, and the zero-demo pretrained point is from
an earlier experiment rather than a new rerun.

Download: [PNG](media/pen_vae_selection_v1/pen_h1_sr_vs_demos.png),
[PDF](media/pen_vae_selection_v1/pen_h1_sr_vs_demos.pdf),
[editable SVG](media/pen_vae_selection_v1/pen_h1_sr_vs_demos.svg),
[per-trial data](media/pen_vae_selection_v1/pen_h1_sr_vs_demos_per_seed.csv),
[aggregated data](media/pen_vae_selection_v1/pen_h1_sr_vs_demos_summary.csv),
and [provenance](media/pen_vae_selection_v1/pen_h1_sr_vs_demos_manifest.json).
Regenerate with `python scripts/plot_pen_h1_demo_efficiency.py`; this plots
recorded results and does not run training or new policy evaluations.

### H=1 PPO learning speed versus raw full actions

![Pen H=1 pretrained VAE versus raw full-action PPO learning curves at every target demo budget](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_all_demos.png)

The grey dashed reference is raw full-action PPO, with no BC or demonstrations.
The same baseline is repeated in every panel. Orange uses the source-pretrained
unconditional VAE, with the indicated number of Pen training demonstrations.
Each curve shows mean ± sample SD across three runs, including the initial
evaluation. No smoothing or interpolation is applied; bands are bounded to
0–100%. All policies receive standard observations and use the same 50M
physical-interaction budget, hidden layers, optimizer, and evaluation cadence.
The raw baseline now uses Owen's Week 1 Pen runs, with initial sigma 1.0;
VAE latent sigma is also 1.0. Owen recorded evaluations every 5M steps,
versus every 1M for the transfer policies, and did not log step-zero SR.

| Policy | Mean SR over training (normalized AUC) | First observed 90% SR (M steps) | Sustained 90% SR (M steps) |
|---|---:|---:|---:|
| Full-action PPO (Owen) | 72.2% | 25.0 | 25.0 |
| Pretrained VAE, 0 target demos | 52.3% | 2/3 seeds reached | 2/3 seeds sustained |
| Pretrained VAE, 2 target demos | 68.1% | 26.7 | 33.1 |
| Pretrained VAE, 4 target demos | 69.5% | 25.1 | 25.1 |
| Pretrained VAE, 8 target demos | 72.3% | 22.1 | 24.0 |
| Pretrained VAE, 16 target demos | 75.0% | 20.4 | 20.4 |
| Pretrained VAE, 20 target demos | 66.1% | 33.4 | 33.4 |

Areas use trapezoidal integration over the common recorded interval
131,072–49,938,432 physical steps, divided by that interval's length. No
unrecorded initial baseline score is fabricated.
Threshold times are computed separately for each seed and then averaged;
"sustained" requires every remaining recorded evaluation to stay at or above
90%. A threshold-time mean is omitted when any seed does not reach/sustain it.
There are only three trials, with a fixed source-pretraining seed.

**Online PPO sample-efficiency gains depend on the target-demo budget.** With
two demos the VAE has lower mean success over training than Owen's raw-action
baseline and is slower to sustain 90%, despite its high final score. The
8-demo case has similar mean success over training; 16 demos learns earlier,
whereas 20 demos provides no speed advantage. The
zero-demo source-only VAE is slower and less successful than the full-action
baseline. These plots count target PPO interactions; they do not include the
offline source/target demo data or VAE-fitting compute.

Presentation exports: [two-demo comparison PNG](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_2demos.png),
[PDF](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_2demos.pdf),
[SVG](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_2demos.svg);
all-budget [PDF](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_all_demos.pdf)
and [SVG](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_all_demos.svg).
[Per-seed measurements](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_per_seed.csv),
[aggregate measurements](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_summary.csv),
[raw plotted curves](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_curves.csv), and
[source provenance](media/pen_vae_selection_v1/pen_h1_ppo_efficiency_manifest.json)
are preserved. Regenerate with `python scripts/plot_pen_h1_ppo_efficiency.py`.

## Pen unconditional chunked-VAE transfer — complete

The [H=4/H=8 extension](experiments/pen_chunk_transfer_v1/) adds action chunks to
the validation-selected Pen few-demo comparison. It trains **two source priors,
60 target VAEs, and 60 PPO policies**, without rerunning the H=1 or BC controls:

| Chunk length | Target initialization | Training-demo budgets | Seeds | Target VAE fits / PPO runs |
|---|---|---|---|---:|
| 4 | Scratch / pretrained | 2, 4, 8, 16, 20 | 0, 1, 2 | 30 / 30 |
| 8 | Scratch / pretrained | 2, 4, 8, 16, 20 | 0, 1, 2 | 30 / 30 |

Every VAE is **unconditional, latent dimension 8**, with the shared 24-actuator
interface matching all of Pen's native actions. The two source VAEs are trained
on **Relocate+Door+Hammer**, excluding Pen from both fitting and source checkpoint
selection. Existing native Door/Hammer chunked VAEs decode 28/26 actuators and
cannot directly initialize these shared-24-action models. Their checkpoints
remain available in the Hugging Face section above.

The source pool reuses the exact balanced 4,000 training and 1,000 validation
window-center rows from the H=1 source prior. Full chronological episodes are
chunked **before** the centers are sampled, so shuffled sampled actions are
never mistaken for temporal sequences. Each chunk contains H consecutive native
commands in canonical actuator order. Windows never cross an episode or task
boundary; the episode's final command is repeated for end padding.

Target subsets are identical to `pen_vae_selection_v1`, paired across chunk
length and initialization. Demo counts refer to training episodes and exclude
five validation episodes used for checkpoint selection. The shared
`latact.train_reps.train_vae` trainer runs 20,000 updates with beta 0.001,
batch 256, AdamW lr 0.001/weight decay 0.0001, cosine decay, and 256×3
ELU/LayerNorm networks. It restores the lowest-validation-ELBO checkpoint, logs
the selected update, and records reconstruction curves. Loss sums over H×24
action scalars with beta unchanged, matching Owen's chunked VAE protocol.
Reconstruction scores are **validation** scores, not independent test estimates.
Both per-scalar full-chunk MSE and first-action MSE are recorded; the latter
compares reconstruction of the same starting action across H=1/4/8.

PPO uses the frozen decoder, standard observations, no policy BC, initial latent
sigma 1.0, and the same 50M requested physical-step budget as H=1
(49,938,432 executed). With 4,096 environments, unroll is **8 decisions for H=4
and 4 for H=8**, retaining 131,072 physical steps per update. Macro rewards use
per-physical-step gamma 0.99; GAE lambda stays 0.95 per policy decision, matching
Owen's implementation. GPU evaluation retains the Pen comparison's 256
deterministic episodes approximately every 1M physical steps. These results
are compared with the existing H=1 VAE and native-action BC policies.

All **62 VAE fits and 60 PPO runs completed** on November 30 at 09:43 UTC.
Twenty PPO runs executed locally and forty on Fir after successful H=4/H=8
GPU smoke tests. All models passed the
[completion audit](runs_gpu/pen_chunk_transfer_v1/summary/validation.json).
Completion is recorded in
`logs/pen-chunk-transfer-launch.json` and
`runs_gpu/pen_chunk_transfer_v1/monitor/status.json`; the monitor refreshes
summaries under `runs_gpu/pen_chunk_transfer_v1/summary/`, collects the final
models, audits all 122 jobs, and retires unused allocations on completion.

### H=4 pretrained VAE versus raw single-action PPO

![Pen H=4 pretrained VAE versus raw H=1 full-action PPO learning curves](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_all_demos.png)

The pretrained H=4 VAE has higher mean success over training than raw
single-action PPO at every tested positive demo budget. Curves show mean ±
sample SD over three seeds using physical environment steps, including the
initial evaluation. No smoothing or interpolation is applied. The raw-action
baseline is the same three completed Pen runs as in the H=1 comparison above.

| Policy | Mean SR over training (normalized AUC) | Sustained 90% SR (M physical steps) |
|---|---:|---:|
| Raw full-action PPO, H=1 (Owen) | 72.2% | 25.0 |
| Pretrained VAE, H=4, 2 demos | 76.5% | 21.4 |
| Pretrained VAE, H=4, 4 demos | 80.7% | 17.7 |
| Pretrained VAE, H=4, 8 demos | 81.4% | 15.8 |
| Pretrained VAE, H=4, 16 demos | 79.9% | 18.0 |
| Pretrained VAE, H=4, 20 demos | 76.6% | 22.7 |

Every seed reaches and sustains 90% SR. Times are computed per seed and then
averaged; sustained SR requires all remaining recorded evaluations to remain
at least 90%. Against Owen's raw-action baseline, at two demos the mean
reduction is about 15% of target physical interactions to sustained 90%; at
eight demos, about 37%. These are observed, coarsely sampled thresholds. This comparison
combines pretrained/adapted VAE decoding with action chunking. It does not
isolate the effect of pretraining, and it excludes offline demo data and VAE
training compute. Raw PPO uses initial native-action sigma 1.0; VAE latent
sigma is 1.0. The same three-seed and five-additional-validation-demo
qualifications apply as in the H=1 comparison.

Presentation exports: [two-demo PNG](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_2demos.png),
[PDF](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_2demos.pdf),
[SVG](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_2demos.svg);
all-budget [PDF](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_all_demos.pdf)
and [SVG](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_all_demos.svg).
[Per-seed measurements](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_per_seed.csv),
[summary](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_summary.csv), and
[provenance](media/pen_chunk_transfer_v1/pen_h4_ppo_efficiency_manifest.json)
are saved. Regenerate with
`python scripts/plot_pen_h1_ppo_efficiency.py --horizon 4`.

## H=1 transfer to Relocate, Door, and Hammer — running

The [H=1 extension](experiments/transfer_h1_all_v1/) applies the corrected Pen
few-demo experiment to all three other Adroit targets. It adds **105 PPO runs,
90 target VAE fits, and two source-prior fits**. Three matching Hammer source-only
PPO runs are reused, giving **108 result runs** across the three targets.
Completed Pen results are preserved; this extension contains no action chunks
and no new BC runs or policy BC initialization.

| Target | Source VAE tasks | Shared hand actuators | Direct arm actuators | PPO output dimensions |
|---|---|---:|---:|---:|
| Relocate | Pen + Door + Hammer | 24 | 6 | 8 latent + 6 direct |
| Door | Relocate + Pen + Hammer | 24 | 4 | 8 latent + 4 direct |
| Hammer | Relocate + Pen + Door | 24 | 2 | 8 latent + 2 direct |

Every target has **0/2/4/8/16/20 training demos × scratch/pretrained VAE × three
seeds**. At zero demos, the shared hand decoder is frozen at either source-only
weights or random initialization; no target demonstrations fit or select the
VAE. The random shared-hand models reuse the exact untouched seeded CVAE
initializations used for Pen. They contain no learned Pen information. At
positive budgets, both encoder and decoder are fitted on nested whole-episode
subsets, with five additional whole validation episodes for checkpoint
selection. Episode selection matches the existing Pen/Hammer protocol and
is paired between initialization conditions. A zero-demo policy still learns
from 50M target-environment PPO interactions.

All VAEs are **unconditional, latent dimension 8, H=1**, with canonical shared
actuator ordering and matching normalized control ranges/gears. Each source
prior sees all three other tasks and excludes its target from both source
training and validation. The balanced source pool uses 4,000 training and 1,000
validation action rows. The Hammer source prior already matches this protocol
and is reused; new source priors are fitted for Relocate and Door.

The shared `latact.train_reps.train_vae` trainer runs 20,000 updates with beta
0.001, AdamW lr 0.001/weight decay 0.0001, batch 256, cosine decay, and 256×3
ELU/LayerNorm networks. It restores the lowest-validation-ELBO checkpoint and
records its update and reconstruction curves. Reconstruction scores at positive
budgets are validation scores used for model selection.

PPO starts from fresh actor/critic weights, with standard observations, dense
DAPG rewards, frozen hand decoders, 4,096 environments × 32 steps/update, four
epochs, 32 minibatches, lr 3e-4, and a 512–256–128 actor/critic. Initial latent
sigma is 1.0 and direct-arm sigma is 0.2, matching the established hybrid-action
protocol. Every run requests 50M physical steps (49,938,432 executed), with 256
deterministic GPU evaluation episodes approximately every 1M steps. Strict
CPU/GPU simulator parity checks pass for all three tasks. Tests and short GPU
runs verify the native 30/28/26-action interfaces and the separate exploration
scales. The reused Hammer zero-demo policies were checked for matching settings,
source weights, actuator mapping, full step budget, and absent BC initialization.

Eight CPU workers fit the 92 new VAEs. Fifteen PPO runs belong exclusively to
the local GPU (two workers), and ninety to Fir (up to eight H100 slices plus four
full H100s). Fir production depends on smoke tests for all three task interfaces.
Immutable manifests, fixed ownership, and exclusive claims prevent duplicate
training. `logs/transfer-h1-all-launch.json` and
`runs_gpu/transfer_h1_all_v1/monitor/status.json` record progress. The monitor
copies completed VAEs before DONE markers, mirrors learning metrics, refreshes
`runs_gpu/transfer_h1_all_v1/summary/`, collects all final policy files, audits
the 197 new jobs, and retires unused allocations on completion.

### Pen/Relocate H=1 presentation panel

![Pen and Relocate VAE transfer with Owen's raw full-action PPO baselines](media/transfer_h1_all_v1/pen_relocate_sr_vs_demos.png)

The presentation currently focuses on Pen and Relocate: 72 completed VAE PPO
policies, both initializations, six demo budgets including zero, and three seeds.
Next steps: extend the comparison to Door and Hammer and assess H=4 policies by
sample efficiency. Full four-task results remain archived below; this
presentation change does not change the running experiments.

Downloads: [PNG](media/transfer_h1_all_v1/pen_relocate_sr_vs_demos.png),
[PDF](media/transfer_h1_all_v1/pen_relocate_sr_vs_demos.pdf),
[SVG](media/transfer_h1_all_v1/pen_relocate_sr_vs_demos.svg), and
[provenance](media/transfer_h1_all_v1/pen_relocate_manifest.json).
Regenerate with `python scripts/plot_pen_relocate_transfer.py`.

### Four-task H=1 result archive with full-action baselines

![H=1 VAE transfer over target training demos for all four Adroit tasks, with raw full-action PPO references](media/transfer_h1_all_v1/four_task_sr_vs_demos.png)

**Final H=1 results: all four tasks are complete**, covering 144 VAE PPO runs
and 48 three-seed groups across 0/2/4/8/16/20 demos and both initializations.
All completed models passed the study audits. Blue/orange points use mean ±
sample SD; horizontal grey dashed lines and bands are completed raw native-action
H=1 PPO references with no demonstrations or BC. The same references appear in
the standalone Pen H=1 plot and the Pen H=4/H=8 demo-count plots.

| Target | Raw H=1 baseline SR | Initial native-action sigma | Completed reference cohort |
|---|---:|---:|---|
| Pen | 99.8% ± 0.3% | 1.0 | Owen's Week 1 Pen full-action control |
| Relocate | 92.9% ± 11.7% | approximately 0.2 | Owen's Week 3 sigma study |
| Door | 100.0% ± 0.0% | 1.0 | Owen's Week 3b Door full-action control |
| Hammer | 83.3% ± 27.3% | 1.0 | Owen's Week 3b Hammer full-action control |

Every baseline uses three completed seeds, standard observations, and
49,938,432 physical steps. Values average the last three GPU evaluations per
run. Baseline evaluation cadence is 5M steps for all four tasks;
these are reused reference cohorts, not newly rerun controls with identical
code provenance. The Relocate archive predates explicit reward/source-hash
fields in run metadata. All four baseline cohorts were verified byte-for-byte
against fetched `origin/Owen` at `7530fbe` on November 30. The new Week 3b commit
was pulled and its README results combined with ours. The panel uses one fully
horizontal row. Door/Hammer now use Owen's `week3_dh` controls at sigma 1,
replacing our temporal-study controls at sigma exp(-1). Owen randomizes fixtures
using mocap bodies; the running transfer experiments retain their validated,
frozen batched-model fixture implementation. These are reference comparisons
across implementations and exploration settings. Exact paths, settings, and
per-file hashes are retained in the exported provenance.

Downloads: [PNG](media/transfer_h1_all_v1/four_task_sr_vs_demos.png),
[PDF](media/transfer_h1_all_v1/four_task_sr_vs_demos.pdf),
[editable SVG](media/transfer_h1_all_v1/four_task_sr_vs_demos.svg),
[per-seed baseline data](media/transfer_h1_all_v1/full_action_baselines.csv), and
[provenance](media/transfer_h1_all_v1/four_task_manifest.json).
The Pen chunked demo-count comparison is also available as
[PNG](media/pen_chunk_transfer_v1/pen_chunk_sr_vs_demos.png),
[PDF](media/pen_chunk_transfer_v1/pen_chunk_sr_vs_demos.pdf), and
[SVG](media/pen_chunk_transfer_v1/pen_chunk_sr_vs_demos.svg); its reference always
uses full actions at **H=1**, with no zero-demo chunked VAE results invented.
The final presentation snapshot is available as
[PNG](media/transfer_h1_all_v1/four_task_sr_vs_demos_final.png),
[PDF](media/transfer_h1_all_v1/four_task_sr_vs_demos_final.pdf), and
[SVG](media/transfer_h1_all_v1/four_task_sr_vs_demos_final.svg).
Regenerate with `python scripts/plot_transfer_panels.py --require-complete`.

## H=4 transfer and PPO sample efficiency — launched November 30

`transfer_h4_all_v1` repeats the H=1 transfer study with **unconditional
VAE-8 action chunks of four**. It covers all four targets, both scratch and
pretrained VAE initializations, 0/2/4/8/16/20 target training demos, and three
seeds. Source pretraining excludes the target and uses the same balanced
4,000/1,000 training/validation window centers as H=1. Windows are constructed
within whole episodes before sampling and pad the final action at episode ends.
Positive target budgets use the exact H=1 episode subsets and five additional
validation episodes. The shared trainer runs 20,000 updates and restores the
best validation ELBO checkpoint; beta remains 0.001 on the summed 96-output
reconstruction loss. No BC runs or BC policy initialization are included.

The decoder produces four commands for each of the 24 common hand actuators.
PPO predicts four independent direct commands for every additional native arm
actuator; these outputs remain outside the VAE. Policy output dimensions are
8 for Pen, 32 for Relocate, 24 for Door, and 16 for Hammer. Latent exploration
starts at sigma 1 and direct-arm exploration at sigma 0.2, with learned scales.
The PPO still observes standard state, while the decoder is unconditional.

The physical rollout batch remains 131,072: 4,096 environments × 8 latent
decisions × 4 physical steps. All runs request 50M physical interactions
(49,938,432 actual), use the same PPO hidden layers and optimization settings,
and evaluate every 1M steps. Chunk rewards use per-physical-step gamma 0.99,
with GAE lambda 0.95 per decision, matching the existing Pen chunk protocol.
H=1/H=4 therefore compares different decision horizons and arm sequence
dimensions, with the same physical interaction budget.

**114 new PPO runs** and **93 VAE fits** are planned; thirty completed
positive-budget Pen H=4 policies are verified and reused. Six new Pen zero-demo
policies complete its curve. Zero-demo VAEs are either frozen source-only
models or seeded random networks with no source/target fitting or demo-based
normalization. Three new source priors and ninety target fits run on local
CPUs. Seventeen PPO jobs belong to the local GPU (two workers), and ninety-seven
to an isolated Fir workspace (up to eight H100 slices plus four full H100s).
Exclusive claims and fixed site ownership prevent duplicate execution. All
41 tests and the four local GPU task-interface smoke tests passed. Fir
production is gated on its own four-task smoke test.

The primary comparison is **sample efficiency**, using full learning curves,
normalized area under the success curve, and first/sustained 90% success.
Threshold means require all three seeds to reach the threshold; learning-curve
and demo-count figures show only complete three-seed groups. AUC uses the common
recorded interval 131,072–49,938,432 physical steps. Offline VAE compute and
demonstration acquisition are excluded from that axis. Owen's raw H=1 PPO
references are reused; their 5M evaluation cadence is coarser than transfer
evaluation at 1M steps.

![H=4 VAE transfer over target training demos, completed three-seed groups](media/transfer_h4_all_v1/four_task_sr_vs_demos.png)

[H=1/H=4 learning curves, 2 target demos](media/transfer_h4_all_v1/ppo_efficiency_n2.png),
[20 target demos](media/transfer_h4_all_v1/ppo_efficiency_n20.png),
[per-seed metrics](runs_gpu/transfer_h4_all_v1/summary/rl_per_seed.csv),
[summary](runs_gpu/transfer_h4_all_v1/summary/rl_summary.csv), and
[provenance](media/transfer_h4_all_v1/manifest.json).
The monitor refreshes these outputs as jobs finish. Launch details and scheduler
IDs are in `logs/transfer-h4-all-launch.json`; live status is in
`runs_gpu/transfer_h4_all_v1/monitor/status.json`.

## Directed demonstration action coverage (VAE-free, H=4)

Rows are source tasks, columns are targets; **lower is better**. This is a
proposed predictor of transfer, not a validated measure of task similarity.

![Directed H=4 action coverage, all 25 demos on both sides, diagonal fixed to zero](media/motion_distance_all_v2/directed_action_distance.png)

All 25 demos are used for each source and target. Source references contain
**3,000 chunks: 120 from each demo**, sampled without replacement. Target queries
use all complete four-step windows. The same source draw is reused across target
columns. Distances are averaged within each target trajectory and then equally
across all 25 trajectories. Mean ± sample SD uses ten reference-subsampling seeds.
**Diagonal entries are fixed to zero by convention.**

The same 24 shared hand/wrist actuators are matched by name. Their common physical
bounds and normalized commands are preserved, with no task-wise standardization.
Consecutive four-command windows flatten to 96 coordinates; incomplete end windows
are dropped, with no padding or cross-trajectory windows. Cross-task distance is
the nearest source chunk's squared Euclidean distance divided by 96.

Pen has the largest cross-task action distances. Hammer→Door is
**0.04452 ± 0.00025**; Door→Hammer is **0.08121 ± 0.00035**.

Run `.venv/bin/python -m latact.motion_distance` to regenerate this all-demo
matrix. The earlier held-out protocol remains archived in `media/motion_distance_v1`;
`--protocol heldout` can generate a new held-out comparison separately.
No GPU or VAE checkpoints are needed.

Downloads: [mean matrix](media/motion_distance_all_v2/matrix_mean.csv),
[SD matrix](media/motion_distance_all_v2/matrix_std.csv),
[per-seed distances](media/motion_distance_all_v2/per_seed.csv),
[per-trajectory distances](media/motion_distance_all_v2/per_target_trajectory.csv),
[configuration and provenance](media/motion_distance_all_v2/results.json),
[trajectory pools](media/motion_distance_all_v2/splits.json),
[reference sample rows](media/motion_distance_all_v2/reference_samples.npz),
[PDF](media/motion_distance_all_v2/directed_action_distance.pdf), and
[editable SVG](media/motion_distance_all_v2/directed_action_distance.svg).
