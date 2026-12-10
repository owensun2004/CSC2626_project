# Learning Compact Latent Actions for Dexterous Manipulation

CSC2626 final project (Natasha Yang, Kirill Utyashev, Shengxiang Sun, Chang Liu). **Report: [`report/main.pdf`](report/main.pdf)**
(LaTeX source in `report/`).

PPO learns to control a 24–30-actuator ADROIT hand through a **frozen decoder learned from 25 human demonstrations**. We
compare full joints, PCA, DCT, (chunked) VAEs, sparse AEs and VQ-VAEs on relocate, pen, door and hammer. Main result: decoding
one 8-D latent into a chunk of 4 actions reaches 80% success 3× (relocate) to 5× (hammer) faster than full-joint PPO.

![four-task results](report/figs/fig_results.png)

For a status / handover summary see [`HANDOVER.md`](HANDOVER.md). This README documents the shared code base (`latact/`, `scripts/`) and the relocate / pen / four-task experiments. Teammates'
experiments live in `experiments/` and in their sections further below.

## Repository map
| path | contents |
|---|---|
| `latact/envs.py` | CPU environments (gymnasium-robotics ADROIT) with the DAPG reward sign fix, state variants used as decoder context |
| `latact/mjx_env.py` | GPU port of all four tasks (MuJoCo-Warp / MJX), 4096 envs share one model |
| `latact/demos.py` | converts the D4RL `*-human-v1.hdf5` demos into `data/<task>_human.npz` (every state variant recomputed in the simulator) |
| `latact/action_reps.py`, `latact/train_reps.py` | PCA, DCT, CVAE, chunked CVAE, sparse AE, VQ-VAE, raw full-joint chunks; training + held-out metrics |
| `latact/ppo_jax.py` | GPU PPO through a frozen decoder (`--rep`), action chunks, `--repeat`, BC init, per-5M-step GPU evaluation |
| `latact/viz.py` | CPU-simulator evaluation (`evalcpu`), videos, latent traversals, rollout anatomy |
| `latact/validate_mjx.py`, `scripts/validate_door_hammer.py` | GPU-vs-CPU equivalence checks (report Table I) |
| `latact/ppo.py` | first-week CPU PyTorch PPO (kept for the week-1 runs; the policy loader in `viz.py` reuses its classes) |
| `latact/plots.py`, `latact/plots_week3.py`, `scripts/build_page.py` | weekly result plots and the results web page |
| `scripts/make_figures.py` | **every figure and table of the report** (+ `--slides` for the deck) |
| `scripts/train_all_reps.sh` | every decoder used in the report |
| `scripts/make_week3_jobs.py`, `make_pen_ablation_jobs.py`, `make_four_task_jobs.py` | job lists in `scripts/jobs/` |
| `scripts/run_queue.py`, `scripts/queue.sh` | run a job list on the GPU (skips finished runs; RAM-capped) |
| `runs_gpu/<group>/<task>/<run>/<obs>/s<seed>/` | per run: `args.json`, `train.csv` (learning curve), `cpu_eval.json`; checkpoints on Hugging Face |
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

## Implementation notes
**Tasks.** `AdroitHand{Relocate,Pen,Door,Hammer}-v1`, dense DAPG reward, 200-step episodes. Success = goal achieved for >25
steps (>20 for pen) in an episode (DAPG criterion); any-step and final-step success are logged too.

**Reward sign bug in gymnasium-robotics 1.4.2.** Relocate, door and hammer reward `+0.1*||palm - object||` (moving *away* from
the ball / handle / hammer). We use the original DAPG `-0.1` on both CPU and GPU (`envs.relocate_reward`, `door_reward`,
`hammer_reward`). The CPU runs in `runs/week1/relocate` still used the buggy reward.

**State variants** (`latact/envs.py`), used as policy input (`--obs_mode`) or decoder context (`--conds`):
| name | contents | dim (reloc / pen) |
|---|---|---|
| `priv` | std obs + full MuJoCo qpos & qvel (hand + object) + log(1 + hand touch sensors) | 117 / 111 |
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

**Completed 2026-11-26:** 72 BC fits and 176 PPO runs, using original D4RL human
v1 demonstrations, corrected DAPG dense shaped rewards, and GPU PPO. The hybrid
local/Fir sweep finished in 10 hours 37 minutes. No additional physics domain
randomization was used. All runs are complete; the new Hammer-transfer and
few-demo adaptation studies have not started.

The 12 encoder/decoder checkpoints, representation-training settings, held-out
metrics, and SHA256 manifest are available in
[Hugging Face: Door/Hammer checkpoints](https://huggingface.co/theOman/CSC2626_Project/tree/9956412e1d398a0fa308f9abf9fa30866bf887f8/Door_Hammer_checkpoints)
via [upload PR #1](https://huggingface.co/theOman/CSC2626_Project/discussions/1).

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

Full + BC → PPO averages **98.6–100% final success** across both tasks and
observation variants. On Hammer, all 36 main-study BC → PPO runs reach 100%
final success across the six representations and two observation variants.
Door latent results depend strongly on representation and initialization;
observation-conditioned VAE policies are strong without BC, while BC sometimes
reduces their final success. The two-seed sigma comparison supports sigma 1.0
over 0.368 for Door VAE-obs scratch PPO (96.1% versus 0%); it does not establish
a universally best sigma across representations and tasks.

Archived [experiment settings and historical command lists](experiments/extension_v1/)
and [per-run metrics](runs_gpu/extension_v1/) accompany the figures. Final tables
are in [`runs_gpu/extension_v1/summary/`](runs_gpu/extension_v1/summary/):

- [Main results](runs_gpu/extension_v1/summary/main_study.csv) and
  [BC-only results](runs_gpu/extension_v1/summary/bc_only.csv).
- [Matched-seed sigma comparison](runs_gpu/extension_v1/summary/sigma_summary.csv)
  and [paired differences](runs_gpu/extension_v1/summary/sigma_paired_deltas.csv).
- [Individual runs](runs_gpu/extension_v1/summary/per_seed.csv),
  [completion validation](runs_gpu/extension_v1/summary/validation.json), and
  [artifact hashes](runs_gpu/extension_v1/summary/artifact_sha256.json).
- [Representation fit metadata](runs_gpu/extension_v1/representation_metrics/),
  [CPU/GPU simulator checks](runs_gpu/extension_v1/validation/), and
  [four selected CPU policy evaluations](runs_gpu/extension_v1/cpu_spotcheck_1240/).

These main tables use each run's final evaluation. The Owen-style summary bars
use the last three evaluations per seed, as stated in their captions. Model
weights, raw demonstrations, worker logs, and intermediate monitoring snapshots
are excluded from this Git results snapshot.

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

The archived [configuration and source specifications](experiments/transfer_pen_v1/),
[per-run settings and learning curves](runs_gpu/transfer_pen_v1/ppo/),
[VAE fit metadata](runs_gpu/transfer_pen_v1/representation_metrics/), and
[simulator validation](runs_gpu/transfer_pen_v1/validation/pen.json) accompany these results.
Command lists record the historical launches; model weights and demonstration files
are excluded from this Git results snapshot.

The fresh Pen preflight exposed the older GPU port's fixed target-pen orientation.
The pilot carries each goal quaternion into the GPU model and refreshes Warp's
cached target-body/geometry transforms, using full-precision matrix products.
Strict parity checks now cover geometry orientations as well as positions. All
pilot controls are trained afresh with this same simulator correction.
