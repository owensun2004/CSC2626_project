# Implementation notes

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
and success as the CPU envs. Randomization that gymnasium-robotics applies by editing the model lives in per-env state instead: the
relocate object offset in its slide joints, the door-frame / nail-board position and the pen target orientation as per-env
model inputs (the runs in the report used mocap bodies for door / hammer; both versions pass `scripts/validate_door_hammer.py`). PPO defaults: 4096 envs × 32-step
unroll, 4 epochs × 32 minibatches, policy/value MLP 512-256-128 (SiLU), 30–110k env steps/s. Keep `naccdmax` small (8/env) or
Warp runs out of memory inside CUDA-graph capture. GPU vs CPU (`media/validate_<task>.json`): one-step errors ~1e-7 (median),
identical open-loop demo replay success, and every reported success rate is re-measured on the CPU simulator.

**Older CPU pipeline** (week 1): `python -m latact.ppo --task relocate --rep <decoder> --out runs/x` (16 envs × 256 steps,
10 epochs, minibatch 512), batch runner `python scripts/run_queue.py scripts/jobs/jobs_week1.txt --jobs 24`.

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
all four tasks, validates raw HDF5 arrays, and reuses existing files; use `--force` to rebuild.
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
