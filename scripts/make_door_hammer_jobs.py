"""Door / hammer runs on OUR MJX stack, matching the slide-3 methods on relocate / pen
(std obs, sigma 1 for every action space = the pen setting, 50M steps, seeds 0-2)
-> runs_gpu/week3_dh/<task>/<name>/std/s<seed>; writes scripts/jobs_gpu_week3_dh.txt
  full, full_R4 (each action executed 4x), pca8, vae8std (per-step VAE, decoder sees std obs),
  vae8none_H4 (ours: one z -> next 4 actions, unconditioned decoder); then vae8std_H4 as an extra.
Order: seed-major so every method gets seed 0 first.
  python scripts/make_door_hammer_jobs.py
"""
import os

BASE = "python -m latact.ppo_jax --task {t} --obs_mode std --total_steps 50000000 --init_logstd 0.0000"
M = [("full", "full", ""), ("full_R4", "full", " --repeat 4 --unroll 8"), ("pca8", "reps/{t}/pca_k8.pt", ""),
     ("vae8std", "reps/{t}/vae_std_z8_b0.001.pt", ""), ("vae8none_H4", "reps/{t}/vae_none_z8_b0.001_H4.pt", " --unroll 8")]
X = [("vae8std_H4", "reps/{t}/vae_std_z8_b0.001_H4.pt", " --unroll 8")]
lines = []
for group in [M, X]:
    for s in [0, 1, 2]:
        for t in ["door", "hammer"]:
            for name, rep, extra in group:
                rep = rep.format(t=t)
                if rep != "full" and not os.path.exists(rep):
                    print("not yet:", rep)
                out = f"runs_gpu/week3_dh/{t}/{name}/std/s{s}"
                lines.append(f"{BASE.format(t=t)} --rep {rep} --seed {s}{extra} --out {out} && (python -m latact.viz evalcpu "
                             f"--ckpt {out}/best.pkl --out {out}/cpu_eval.json > {out}/cpu_eval.log 2>&1 || true)")
open("scripts/jobs_gpu_week3_dh.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "runs")
