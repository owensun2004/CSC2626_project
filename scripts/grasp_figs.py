"""Relocate / Door / Hammer SAC (VAE-8, chunk x4) success curves, same style as scripts/slide_figs.py.
  python scripts/grasp_figs.py [out_dir]   (default presentation/figs)
Writes: fig_grasp.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "presentation/figs"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False})
INK, MUTED = "#1f2328", "#6b7280"
C_OURS = "#d55e00"

RUNS = [("Relocate", "runs_grasp/sac_vae_none_z8_b0.001_H4_s0_1130_003337"),
        ("Door", "runs_grasp/door_sac_vae8none_H4_s0_1201_091633"),
        ("Hammer", "runs_grasp/hammer_sac_vae8none_H4_s0_1201_095126")]


def fig_grasp():
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.3), gridspec_kw=dict(wspace=0.12))
    for ax, (name, run) in zip(axs, RUNS):
        d = pd.read_csv(f"{run}/train.csv")
        e = d.dropna(subset=["eval_success"])
        x, y = e.env_steps.values / 1e6, e.eval_success.values * 100
        h, = ax.plot(x, y, color=C_OURS, lw=2.4, zorder=3)
        # curriculum: first step where start-state difficulty reaches 1.0
        full = d.loc[d.level >= 1.0, "env_steps"]
        if len(full):
            xf = full.iloc[0] / 1e6
            ax.axvline(xf, color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
            ax.text(xf + 0.03, 4, "full\ndifficulty", fontsize=8.5, color=MUTED, va="bottom", ha="left")
        ax.set_xlim(0, 2), ax.set_ylim(0, 102), ax.set_yticks([0, 25, 50, 75, 100]), ax.set_xticks([0, 1, 2])
        ax.set_title(name, loc="left", fontweight="bold", fontsize=11.5)
        ax.set_xlabel("env steps (M)", fontsize=10)
        ax.tick_params(labelsize=9.5)
    axs[0].set_ylabel("success rate (%)", fontsize=10)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    fig.legend([h], ["SAC + VAE-8, chunk of 4 actions"], loc="lower center", fontsize=9.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.27)
    fig.savefig(f"{OUT}/fig_grasp.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    fig_grasp()
    print("ok")
