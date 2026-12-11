"""Pen versions of the relocate action-chunk / action-repeat ablations (std obs, sigma 1 = the pen baselines' setting,
50M steps, seeds 0-2) -> runs_gpu/week3_pen/pen/<name>/std/s<seed>; writes scripts/jobs/jobs_gpu_week3_pen.txt
  chunk  : VAE decodes the next 4 actions per z (decoder sees nothing / std obs)
  repeat : each per-step action executed 4x (full joints, PCA-8, VAE-8 nothing / std obs)
  + seed 2 of the per-step VAE-8 (decoder sees nothing), which week 2 only ran with 2 seeds
  python scripts/make_pen_ablation_jobs.py
"""
import os

BASE = "python -m latact.ppo_jax --task pen --obs_mode std --total_steps 50000000 --init_logstd 0.0000"
jobs = []
for s in [0, 1, 2]:
    for c in ["none", "std"]:
        jobs.append((f"vae8{c}_H4", f"reps/pen/vae_{c}_z8_b0.001_H4.pt", s, " --unroll 8"))
    for name, rep in [("full", "full"), ("pca8", "reps/pen/pca_k8.pt"), ("vae8none", "reps/pen/vae_none_z8_b0.001.pt"),
                      ("vae8std", "reps/pen/vae_std_z8_b0.001.pt")]:
        jobs.append((f"{name}_R4", rep, s, " --repeat 4 --unroll 8"))
jobs.append(("vae8none", "reps/pen/vae_none_z8_b0.001.pt", 2, ""))
lines = []
for name, rep, s, extra in jobs:
    assert rep == "full" or os.path.exists(rep), rep
    out = f"runs_gpu/week3_pen/pen/{name}/std/s{s}"
    lines.append(f"{BASE} --rep {rep} --seed {s}{extra} --out {out} && (python -m latact.viz evalcpu --ckpt {out}/best.pkl "
                 f"--out {out}/cpu_eval.json > {out}/cpu_eval.log 2>&1 || true)")
open("scripts/jobs/jobs_gpu_week3_pen.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "runs")
