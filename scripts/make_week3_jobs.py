"""Week 3 job lists (relocate, std obs, 50M steps, seeds 0-2), local 3090 only.
  A) sigma sweep: {full, pca8, vae8std} x {no BC, BC} x sigma {0.2, 0.37, 0.6, 1.0} (+ {1.6, 2.7} for pca8/vae8std)
     -> runs_gpu/week3_sigma/relocate/<rep>[+bc]_sig<sigma>/std/s<seed>
  B) VAE variants at sigma 1.0 (the best latent sigma from week 2):
     latent size {2,4,8,16} (cond std, beta 1e-3); beta {1e-4,1e-3,1e-2,0.1} (z8, cond std);
     decoder conditioning {none, hand, std, priv} at z {4, 8, 16} (beta 1e-3)
     -> runs_gpu/week3_vae/relocate/vae<z><cond>_b<beta>/std/s<seed>
  C) action-chunk VAEs (H 4/8), D) VAE MLP width/depth, E) sparse autoencoder z8 std (L1 0/1e-4/1e-3/1e-2), all at sigma 1.0
  F) action repeat R=4 control (full/pca8/vae8std/vae8none at their best sigma), G) VQ-VAE z8 std (K 512/64, snap vs continuous)
Earlier runs whose saved args match exactly (and that started after the last code change) are symlinked
instead of re-run; everything else goes into scripts/jobs/jobs_gpu_week3.txt.
  python scripts/make_week3_jobs.py
"""
import glob
import json
import math
import os
import pickle

SEEDS = [0, 1, 2]
SIGMAS = {"0.2": math.log(0.2), "0.37": -1.0, "0.6": math.log(0.6), "1.0": 0.0}
SIGMAS_HI = {"1.6": math.log(1.6), "2.7": 1.0}  # latents only: week-3 sweep showed latent success still rising at sigma=1
BASE = "python -m latact.ppo_jax --task relocate --obs_mode std --total_steps 50000000"
DEMOS = "data/relocate_human.npz"
CODE_TIME = 1794878896  # 2026-11-16 20:28:16 -0500, commit 18a036f = last change to ppo_jax/mjx_env/envs/action_reps


def vae(z, cond, beta="0.001"):
    return f"reps/relocate/vae_{cond}_z{z}_b{beta}.pt"


REP = {"full": "full", "pca8": "reps/relocate/pca_k8.pt", "vae8std": vae(8, "std")}
jobs = []  # (out, rep, init_logstd, bc)
for name, rep in REP.items():
    for bc in [False, True]:
        for sl, ls in {**SIGMAS, **(SIGMAS_HI if name != "full" else {})}.items():
            for s in SEEDS:
                jobs.append((f"runs_gpu/week3_sigma/relocate/{name}{'+bc' if bc else ''}_sig{sl}/std/s{s}", rep, ls, bc, s))
vcfg = {(z, "std", "0.001") for z in [2, 4, 8, 16]} | {(8, "std", b) for b in ["0.0001", "0.001", "0.01", "0.1"]}
vcfg |= {(z, c, "0.001") for z in [4, 8, 16] for c in ["none", "hand", "std", "priv"]}
for z, c, b in sorted(vcfg, key=lambda t: (t[0], t[1], float(t[2]))):
    for s in SEEDS:
        jobs.append((f"runs_gpu/week3_vae/relocate/vae{z}{c}_b{b}/std/s{s}", vae(z, c, b), 0.0, False, s))

# C) action chunks: one z decodes the next H actions (policy decides every H steps); unroll = 32 // H decisions per update
#    keeps env steps per PPO update (and the number of updates) equal to the H=1 runs
for H in [4, 8]:
    for z in [8, 16]:
        for c in ["none", "std"]:
            for s in SEEDS:
                jobs.append((f"runs_gpu/week3_chunk/relocate/vae{z}{c}_H{H}/std/s{s}", f"reps/relocate/vae_{c}_z{z}_b0.001_H{H}.pt",
                             0.0, False, s, f" --unroll {32 // H}"))
# D) decoder/encoder MLP size (default 3 x 256): width 128/512/1024 at 3 layers, depth 2/5 at width 256
for tag in ["w128", "w512", "w1024", "L2", "L5"]:
    for s in SEEDS:
        jobs.append((f"runs_gpu/week3_arch/relocate/vae8std_{tag}/std/s{s}", f"reps/relocate/vae_std_z8_b0.001_{tag}.pt", 0.0,
                     False, s, ""))
# E) sparse autoencoder (z=8, decoder sees std obs, same MLPs as the VAE; L1 weight lam replaces the KL weight; 0 = plain AE)
for lam in ["0", "0.0001", "0.001", "0.01"]:
    for s in SEEDS:
        jobs.append((f"runs_gpu/week3_sae/relocate/sae8std_b{lam}/std/s{s}", f"reps/relocate/sae_std_z8_b{lam}.pt", 0.0, False, s,
                     ""))
# F) action-repeat control for C: each per-step action executed R=4 times (policy decides every 4 steps, same unroll as
#    H=4), each action space at its best per-step sigma -> is the chunk gain learned multi-step structure or just fewer decisions?
for name, rep, ls in [("full", "full", math.log(0.2)), ("pca8", "reps/relocate/pca_k8.pt", math.log(1.6)),
                      ("vae8std", vae(8, "std"), 0.0), ("vae8none", vae(8, "none"), 0.0)]:
    for s in SEEDS:
        jobs.append((f"runs_gpu/week3_repeat/relocate/{name}_R4/std/s{s}", rep, ls, False, s, " --repeat 4 --unroll 8"))
# G) VQ-VAE (TA): z8 std, commitment 0.25; codebook K 512 / 64; snap = z snapped to the nearest code (discrete action
#    space explored by a Gaussian) vs cont = the same decoder fed continuous z
for tag, f in [("K512", "K512"), ("K512cont", "K512_cont"), ("K64", "K64")]:
    for s in SEEDS:
        jobs.append((f"runs_gpu/week3_vq/relocate/vq8std_{tag}/std/s{s}", f"reps/relocate/vq_std_z8_b0.25_{f}.pt", 0.0, False, s, ""))
jobs = [j if len(j) == 6 else j + ("",) for j in jobs]


def run_args(d):
    if os.path.exists(f"{d}/args.json"):
        return json.load(open(f"{d}/args.json"))
    if os.path.exists(f"{d}/best.pkl"):
        return pickle.load(open(f"{d}/best.pkl", "rb"))["args"]


DEFAULTS = dict(num_envs=4096, unroll=32, epochs=4, minibatches=32, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.0,
                vf_coef=0.5, max_grad_norm=1.0, hidden="512,256,128", bc_steps=5000, eval_every=5_000_000, eval_envs=256,
                naccd_per_env=8, graph_mode=None, total_steps=50_000_000, task="relocate", obs_mode="std")
old = {}
for d in glob.glob("runs_gpu/week[12]*/relocate/*/std/s*"):
    a = run_args(d)
    if a is None or not all(os.path.exists(f"{d}/{f}") for f in ["DONE", "best.pkl", "train.csv"]):
        continue
    # start time = args.json mtime (written once at start); runs without it were synced from madagascar and all started
    # after week 1 (>= 2026-11-16 21:53), i.e. after the last code change
    t0 = os.path.getmtime(f"{d}/args.json") if os.path.exists(f"{d}/args.json") else CODE_TIME
    if t0 < CODE_TIME or any(a.get(k) != v for k, v in DEFAULTS.items()):
        print("not reusable:", d)
        continue
    old[(a["rep"], round(a["init_logstd"], 4), bool(a["bc_demos"]), a["seed"])] = d

todo, linked = [], 0
for out, rep, ls, bc, s, extra in jobs:
    src = None if extra else old.get((rep, round(ls, 4), bc, s))  # extra flags (unroll/repeat) never match old runs
    if src and not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.symlink(os.path.relpath(src, os.path.dirname(out)), out)
    if os.path.islink(out):
        linked += 1
        continue
    todo.append(f"{BASE} --rep {rep} --seed {s} --init_logstd {ls:.4f}" + (f" --bc_demos {DEMOS}" if bc else "") + extra + f" --out {out}"
                + f" && (python -m latact.viz evalcpu --ckpt {out}/best.pkl --out {out}/cpu_eval.json > {out}/cpu_eval.log 2>&1 || true)")
for r in {j[1] for j in jobs}:
    assert r == "full" or os.path.exists(r), r
todo.sort(key=lambda c: c.split("--out ")[1].split()[0].endswith("/s2"))  # stable: all seeds 0-1 first (sigma sweep, then VAE), then seed 2
open("scripts/jobs/jobs_gpu_week3.txt", "w").write("\n".join(todo) + "\n")
print(f"{len(jobs)} runs: {linked} reused, {len(todo)} to train")
