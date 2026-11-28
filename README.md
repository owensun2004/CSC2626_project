# Learning Compact Latent Actions for Dexterous Manipulation — Owen's branch

Tasks on this branch: **ADROIT relocate** (pick-and-place, 30-D action) and **ADROIT pen** (in-hand reorientation, 24-D action).
Door and hammer are handled by the other half of the group.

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

## Bug in gymnasium-robotics 1.4.2 relocate reward
`AdroitHandRelocate-v1` uses `+0.1*||palm-obj||` (rewards moving away from the ball). We use the original DAPG `-0.1` on both CPU and GPU.
CPU runs in `runs/week1/relocate` used the buggy reward.

## Week 2 results (GPU PPO, 50M steps, 3 seeds; BC pilot 2 seeds)
![summary](media/gpu_week2_summary.png)
Curves: `media/gpu_week2_curves_{std,priv}.png`, BC pilot `media/gpu_week2_bc_curves.png`. Videos: `media/gpu_week2_relocate_*.mp4`.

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

## Ablation: exploration noise vs BC init (relocate, std obs, 2 seeds) + unconditional VAE
![abl](media/gpu_week2_abl_curves.png)
- The BC pilot's latent "failure" was the exploration noise: latents need init σ=1.0 (PCA-8 53%→1%, VAE-8 std 90%→31% at σ=0.37);
  full joints need σ=0.37 (0% at σ=1.0 even with BC). At the right σ, BC helps: full+BC 100% vs 42%; PCA-8+BC 72% vs 53%.
- VAE-8 with an unconditioned decoder (decoder alone: 0% success) reaches 98% relocate with priv obs, 69% with std obs, 99% pen:
  the latent-space gain is not just a policy-like decoder.
Results page builder: `scripts/build_page.py` (videos + rollout anatomy per policy from `scripts/render_all.py`).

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
