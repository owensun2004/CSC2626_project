"""Compare RL grasp + coding with coding baselines with and without demo DMPs.

Plot held-out success after each recorded LLM iteration, one panel per task.
  python scripts/code_grasp_figs.py [--no-dmp] [presentation/figs] [door,hammer,relocate]
Each run: (task, label, run dir, held-out eval file inside iter_XX/, color, style).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False})
INK = "#1f2328"
MAX_ITERS = 5                # plot the first 5 LLM iterations of every run
C_OURS, C_CODE, C_CODE_DMP = "#d55e00", "#4b5563", "#9ca3af"

RC = "runs_code"
RUNS = [  # These runs use the same LLM, effort, test seeds, and 400-step episode budget.
    ("relocate", "RL grasp + coding (ours)", f"{RC}/relocate_grasprl_claude_code_20261201-114817", "heldout/test_eval.json", C_OURS, "-"),
    ("relocate", "Coding only", f"{RC}/relocate_codeonly_nodmp_400_20261201-122541", "test_eval.json", C_CODE, "-"),
    ("relocate", "Coding only + demo DMPs", f"{RC}/relocate_codeonly_dmp_400_20261201-122541", "test_eval.json", C_CODE_DMP, "--"),
    ("door", "RL grasp + coding (ours)", f"{RC}/door_grasprl_claude_code_20261201-122541", "test_eval.json", C_OURS, "-"),
    ("door", "Coding only", f"{RC}/door_codeonly_nodmp_400_20261201-122541", "test_eval.json", C_CODE, "-"),
    ("door", "Coding only + demo DMPs", f"{RC}/door_codeonly_dmp_400_20261201-122541", "test_eval.json", C_CODE_DMP, "--"),
    ("hammer", "RL grasp + coding (ours)", f"{RC}/hammer_grasprl_claude_code_20261201-121630", "test_eval.json", C_OURS, "-"),
    ("hammer", "Coding only", f"{RC}/hammer_codeonly_nodmp_400_20261201-122541", "test_eval.json", C_CODE, "-"),
    ("hammer", "Coding only + demo DMPs", f"{RC}/hammer_codeonly_dmp_400_20261201-122541", "test_eval.json", C_CODE_DMP, "--"),
]


def curve(run, f):
    ys = []
    last_eval = 0
    for i in range(MAX_ITERS):
        p = os.path.join(run, f"iter_{i:02d}", f)
        if os.path.isfile(p):
            with open(p) as data:
                ys.append(100 * json.load(data)["summary"]["success"])
            last_eval = i + 1
        else:
            ys.append(float("nan"))
    return range(1, last_eval + 1), ys[:last_eval]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", nargs="?", default="presentation/figs")
    parser.add_argument("tasks", nargs="?", default="door,hammer,relocate", help="comma-separated task names")
    parser.add_argument("--no-dmp", action="store_true", help="show only RL grasp + coding and coding only")
    args = parser.parse_args()
    tasks = args.tasks.split(",")
    fig, axs = plt.subplots(1, len(tasks), figsize=(3.9 * len(tasks) if len(tasks) > 1 else 5.2, 3.3), sharey=True,
                            gridspec_kw=dict(wspace=0.12), squeeze=False)
    axs = axs[0]
    rows = []
    for ax, task in zip(axs, tasks):
        missing = []
        for t, label, run, f, col, ls in RUNS:
            if t != task or (args.no_dmp and col == C_CODE_DMP):
                continue
            x, y = curve(run, f)
            if not y:
                missing.append(label)
                continue
            if col == C_OURS:
                style = dict(lw=2.6, marker="o", ms=4.5, zorder=4)
            elif col == C_CODE_DMP:
                # Keep both baselines visible when their success rates coincide.
                style = dict(lw=1.3, marker="D", ms=5.5, mfc="none", mew=1.2, zorder=3)
            else:
                style = dict(lw=2.0, marker="o", ms=3.5, zorder=2)
            ax.plot(x, y, ls, color=col, label=label, clip_on=False, **style)
            rows.append((task, label, run, [round(v, 1) for v in y]))
        if missing:
            ax.text(0.98, 0.06, "\n".join(f"{label} unavailable" for label in missing),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=C_CODE)
        ax.set_title(task.capitalize(), loc="left", fontweight="bold", color=INK)
        ax.set_xlim(0.8, MAX_ITERS + 0.2)
        ax.set_xticks(range(1, MAX_ITERS + 1))
        ax.set_ylim(-4, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("LLM iteration")
    axs[0].set_ylabel("success rate (%)")
    h, l = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    if len(tasks) == 1:
        axs[0].legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2 if args.no_dmp else 3)
    caption = "100 held-out episodes per point · 400-step episode limit"
    if any(len(r[3]) < MAX_ITERS for r in rows):
        caption += " · Curves stop at the last recorded evaluation"
    fig.text(0.5, -0.08, caption, ha="center", fontsize=9, color=C_CODE)
    filename = "fig_code_grasp" if len(tasks) == 3 else "fig_code_grasp_" + "_".join(tasks)
    if args.no_dmp:
        filename += "_vs_coding_only"
    os.makedirs(args.out_dir, exist_ok=True)
    fig.savefig(os.path.join(args.out_dir, filename + ".png"), dpi=250, bbox_inches="tight", facecolor="white")
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
