"""Job list for the four-task comparison (report Fig. 3 / Table II) that the relocate and pen runs of earlier weeks did not
already cover. Writes scripts/jobs/jobs_gpu_week3_dh.txt (48 runs, in the order they were run):
  1. raw full-joint action chunks (--rep full_H4: the policy outputs 4 x act_dim) on all four tasks
     -> runs_gpu/week3_fullchunk/<task>/full_H4/std/s<seed>; sigma = each task's full-joint sigma (relocate 0.2, else 1)
  2. door / hammer, std obs, sigma 1 for every action space -> runs_gpu/week3_dh/<task>/<name>/std/s<seed>:
     full, full_R4 (each action executed 4x), pca8, vae8std (per-step VAE, decoder sees std obs),
     vae8none_H4 (ours: one z -> next 4 actions, unconditioned decoder), then vae8std_H4 as an extra.
Every job trains 50M steps and then evaluates best.pkl on 50 CPU-simulator episodes. Run with:
  python scripts/make_four_task_jobs.py && bash scripts/queue.sh scripts/jobs/jobs_gpu_week3_dh.txt >> queue.log 2>&1 &
Needs reps/{door,hammer}/{pca_k8, vae_std_z8_b0.001, vae_{none,std}_z8_b0.001_H4}.pt (README: "Door and hammer").
"""
import os

EVAL = " && (python -m latact.viz evalcpu --ckpt {o}/best.pkl --out {o}/cpu_eval.json > {o}/cpu_eval.log 2>&1 || true)"
PPO = "python -m latact.ppo_jax --task {t} --obs_mode std --total_steps 50000000 --init_logstd {ls} --rep {rep} --seed {s}{x} --out {o}"
lines = []

# 1. raw full-joint chunks, seed-major
FULL_LOGSTD = {"relocate": "-1.6094", "pen": "0.0000", "door": "0.0000", "hammer": "0.0000"}
for s in [0, 1, 2]:
    for t in ["relocate", "pen", "door", "hammer"]:
        o = f"runs_gpu/week3_fullchunk/{t}/full_H4/std/s{s}"
        lines.append(PPO.format(t=t, ls=FULL_LOGSTD[t], rep="full_H4", s=s, x=" --unroll 8", o=o) + EVAL.format(o=o))

# 2. door / hammer
M = [("full", "full", ""), ("full_R4", "full", " --repeat 4 --unroll 8"), ("pca8", "reps/{t}/pca_k8.pt", ""),
     ("vae8std", "reps/{t}/vae_std_z8_b0.001.pt", ""), ("vae8none_H4", "reps/{t}/vae_none_z8_b0.001_H4.pt", " --unroll 8")]
X = [("vae8std_H4", "reps/{t}/vae_std_z8_b0.001_H4.pt", " --unroll 8")]
for group in [M, X]:
    for s in [0, 1, 2]:
        for t in ["door", "hammer"]:
            for name, rep, x in group:
                rep = rep.format(t=t)
                if rep != "full" and not os.path.exists(rep):
                    print("missing (train it first):", rep)
                o = f"runs_gpu/week3_dh/{t}/{name}/std/s{s}"
                lines.append(PPO.format(t=t, ls="0.0000", rep=rep, s=s, x=x, o=o) + EVAL.format(o=o))

os.makedirs("scripts/jobs", exist_ok=True)
open("scripts/jobs/jobs_gpu_week3_dh.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "runs")
