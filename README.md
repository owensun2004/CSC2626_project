# Learning Compact Latent Actions for Dexterous Manipulation — Owen's branch

Original experiments: **ADROIT relocate** (pick-and-place, 30-D action) and **ADROIT pen** (in-hand reorientation, 24-D action).
Completed **Door** (28-D) and **Hammer** (26-D) results are included below alongside the original plots; see [Door/Hammer experiments](#doorhammer-experiments) and the [cross-task Pen pilot](#cross-task-vae-transfer--pen-pilot).

## Setup
```bash
conda create -n latact python=3.11 && conda activate latact
pip install torch "gymnasium-robotics==1.4.2" "minari[hdf5,hf]" mujoco scipy h5py imageio imageio-ffmpeg matplotlib pandas
# demos: original D4RL v1 files (they contain exact per-step qpos/qvel, unlike the Minari v2 versions)
mkdir raw_d4rl && cd raw_d4rl
for t in relocate pen; do wget http://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1/${t}-human-v1.hdf5; done; cd ..
for t in relocate pen; do python -m latact.demos --task $t --src raw_d4rl/$t-human-v1.hdf5 --out data/${t}_human.npz; done
```
Envs: `AdroitHandRelocate-v1`, `AdroitHandPen-v1` (dense reward, 200-step episodes).
Success = goal achieved for >25 (relocate) / >20 (pen) steps in an episode (DAPG criterion); we also log any-step and final-step success.

## Checkpoints (Hugging Face)
All finished PPO checkpoints (`best.pkl` + `train.csv`, `cpu_eval.json`, `args.json`), every decoder in `reps/` and the
processed demos in `data/` are on https://huggingface.co/theOman/CSC2626_Project under `Owen_checkpoints/` (same paths as
here below that folder). From the repo root:
`hf download theOman/CSC2626_Project --include "Owen_checkpoints/*" --local-dir hf_ckpt && cp -r hf_ckpt/Owen_checkpoints/. . && rm -rf hf_ckpt`

## State variants (`latact/envs.py`)
| name | contents | dim (reloc / pen) |
|---|---|---|
| `priv` | std obs + full MuJoCo qpos & qvel (hand + object) + 6 fingertip/palm–object contact flags | 117 / 111 |
| `priv_approx` | std obs + finite-difference velocity of std obs | 78 / 90 |
| `std` | standard Adroit observation | 39 / 45 |
| `proprio` | hand joint angles + goal only (no object info) | 33 / 27 |
| `hand` (decoder cond only) | hand joint angles (the proposal's s_r) | 30 / 24 |

Demo states are exact: we load each stored qpos/qvel into the sim and recompute every feature.
**Gotcha:** in `relocate-human-v1` the stored `infos/obj_pos|palm_pos|target_pos` don't match the stored observations
(up to 0.48 m off). We recover object anchor + target from the obs instead; this reproduces observations to <3 mm.
Open-loop replay of the demo actions from the recovered initial states succeeds 25/25 for relocate.

## Action representations (`latact/action_reps.py`)
All latent spaces are **whitened** so z ~ N(0, I) covers the demo action distribution, which means a fresh PPO policy explores the same region whatever the representation.
- `full`: identity (baseline)
- `pca_k`: top-k principal components of demo actions
- `dct_k`: k lowest-frequency DCT-II components across the actuator index (data-independent basis)
- `vae_<cond>_z<k>_b<beta>`: conditional VAE (proposal Eq. 6), decoder `a = tanh(f(z, cond))`, frozen during RL

Held-out evaluation uses 5 whole demo episodes: reconstruction R², plus **prior coverage**. Prior coverage samples 256 z ~ N(0, I) at each held-out state and takes the best-matching decoded action's MSE, i.e. whether unit-Gaussian exploration can reach the demo action.

## Training
```bash
python -m latact.train_reps --task relocate --demos data/relocate_human.npz --out reps/relocate --linear --conds ''
python -m latact.train_reps --task relocate --demos data/relocate_human.npz --out reps/relocate --conds hand,std,priv
python -m latact.ppo --task relocate --obs_mode std --rep reps/relocate/vae_hand_z8_b0.001.pt --seed 0 --out runs/x
#   --bc_demos data/relocate_human.npz   -> BC-initialize policy mean in the latent space (TA suggestion)
python scripts/run_queue.py scripts/jobs_week1.txt --jobs 24     # batch runner
python -m latact.plots curves --runs runs/week1 --out media/week1_curves.png
python -m latact.viz policy --ckpt runs/.../best.pt --out media/x.mp4
```
PPO: 16 envs × 256 steps, 10 epochs, minibatch 512, lr 3e-4 (linear decay), γ=0.99, λ=0.95, obs + reward normalization, truncation bootstrapping.

## GPU training (MJX / MuJoCo-Warp) — default from now on
`latact/mjx_env.py` is a GPU port of both tasks (same model, reset distribution, obs, reward, success, feature variants).
`latact/validate_mjx.py` checks it against CPU MuJoCo; see `media/gpu_vs_cpu.png`:
one-step obs/reward error ~1e-7 median, demo replay success identical (relocate 25/25, pen 20/25), and GPU-trained policies
score the same when evaluated on the CPU simulator (`python -m latact.viz evalcpu --ckpt run/best.pkl --out x.json`).
```bash
conda activate latact_mjx   # jax[cuda12], mujoco 4.0.1, mujoco-warp 4.0.1, warp-lang (cu12 build on CUDA-12 drivers)
python -m latact.ppo_jax --task pen --obs_mode std --rep reps/pen/vae_hand_z8_b0.001.pt --seed 0 --out runs_gpu/x
```
Defaults: 4096 envs × 32-step unroll, 4 epochs × 32 minibatches, policy/value MLP 512-256-128 (SiLU), ~85-110k env steps/s per GPU.
Notes: pen needs MuJoCo-Warp (plain MJX lacks cylinder-box collisions); keep `naccdmax` small (8/env) or Warp OOMs inside CUDA-graph capture.

## LLM agent in latent action space (`latact/llm_agent.py`)
An LLM (Claude via the Anthropic API, or Codex via `codex exec`) drives the hand by emitting latent actions z that a
frozen decoder from `reps/` turns into joint targets. Each call it gets the current camera image + proprio state,
sparsely sampled past images, a subsampled (state, z) history, its own notes from the last call, and optionally a human
demo encoded into the same latent space (in-context example). Everything is configured in `latact/configs/llm_agent.yaml`
(decoders and demos can be `hf://theOman/CSC2626_Project/...` paths).
```bash
pip install anthropic          # claude backend; credentials from ANTHROPIC_API_KEY or `ant auth login`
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

## Bug in gymnasium-robotics 1.4.2 relocate reward
`AdroitHandRelocate-v1` uses `+0.1*||palm-obj||` (rewards moving away from the ball). We use the original DAPG `-0.1` on both CPU and GPU.
CPU runs in `runs/week1/relocate` used the buggy reward.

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
