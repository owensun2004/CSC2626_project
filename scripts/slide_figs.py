"""Paper-style figures for the final presentation (relocate + pen part).
  python scripts/slide_figs.py <frames_dir> <out_dir>
frames_dir holds high-res renders: rel_{000,020,035,050,120}.png, pen_{000,010,020,030,060}.png, demo_e3_{00,30,55,90}.png
Writes: fig_task.png, fig_method.png, fig_curves.png, fig_ablation.png
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

FR, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False})
INK, MUTED = "#1f2328", "#6b7280"
C_FULL, C_FULLR, C_PCA, C_VAE, C_OURS = "#4b5563", "#9ca3af", "#e69f00", "#0072b2", "#d55e00"


def crop(path, box):  # box in fractions (l, t, r, b)
    im = Image.open(path).convert("RGB")
    W, H = im.size
    return np.asarray(im.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H))))


REL = (0.0, 0.2, 1.0, 1.0)
PEN = (0.05, 0.05, 0.85, 0.75)


# ------------------------------------------------------------------ task filmstrips
def fig_task():
    rel = [crop(f"{FR}/rel_{t:03d}.png", (0.06, 0.2, 0.86, 0.911)) for t in [0, 35, 50]]
    pen = [crop(f"{FR}/pen_{t:03d}.png", (0.05, 0.05, 0.85, 0.761)) for t in [0, 20, 60]]
    fig, axs = plt.subplots(2, 3, figsize=(6.2, 3.05), gridspec_kw=dict(wspace=0.03, hspace=0.16))
    for r, (row, name, ts) in enumerate([(rel, "Relocate: carry the ball to the green target", [0, 35, 50]),
                                         (pen, "Pen: rotate the pen to the green target pose", [0, 20, 60])]):
        for c, im in enumerate(row):
            ax = axs[r, c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.04, 0.06, f"t = {ts[c]}", transform=ax.transAxes, color="white", fontsize=9, fontweight="bold")
        axs[r, 0].set_title(name, loc="left", fontsize=10.5, color=INK, pad=3, x=0.0, ha="left")
    fig.savefig(f"{OUT}/fig_task.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")


# ------------------------------------------------------------------ method diagram
def trap(ax, x, y, w, h, narrow_right, fc, ec):
    d = h * 0.22
    if narrow_right:
        pts = [(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)]
    else:
        pts = [(x, y + d), (x + w, y), (x + w, y + h), (x, y + h - d)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.2, zorder=3))


def arrow(ax, p, q, text=None, toff=(0, 0.13), style="-|>", ls="-", color=INK, rad=0.0, fs=11):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.2, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center", va="bottom", fontsize=fs, color=INK)


def img(ax, arr, x, y, w, border="white", lw=1.5, z=3):
    h = w * arr.shape[0] / arr.shape[1]
    ax.imshow(arr, extent=(x, x + w, y, y + h), zorder=z)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=lw, zorder=z + 0.1))
    return h


def fig_method():
    fig = plt.figure(figsize=(10.6, 3.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13), ax.set_ylim(0, 4.3), ax.axis("off")
    PURPLE, PURPLE_E = "#efe4fb", "#7b5ea7"
    BLUE, BLUE_E = "#dcebf8", "#2b6cb0"
    ORANGE, ORANGE_E = "#fde7d6", "#c2571a"
    # panels
    ax.add_patch(FancyBboxPatch((0.1, 0.12), 5.85, 4.05, boxstyle="round,pad=0,rounding_size=0.12", fc="#fbf7ea", ec="#e7dcb3", lw=1))
    ax.add_patch(FancyBboxPatch((6.2, 0.12), 6.7, 4.05, boxstyle="round,pad=0,rounding_size=0.12", fc="#eaf5ee", ec="#bfdcc9", lw=1))
    ax.text(0.3, 3.92, "Offline: learn the action space from demos", fontsize=12, fontweight="bold", color=INK, va="center")
    ax.text(6.4, 3.92, "Online: PPO acts in the latent space", fontsize=12, fontweight="bold", color=INK, va="center")
    # demo stack
    demos = [crop(f"{FR}/demo_e3_{k}.png", REL) for k in ["00", "30", "55"]]
    for i, d in enumerate(demos):
        img(ax, d, 0.3 + i * 0.13, 1.55 - i * 0.16, 1.45, z=3 + i)
    ax.text(1.08, 0.8, "demos $\\{(s_t, a_t)\\}$", ha="center", fontsize=10.5, color=INK)
    # encoder -> z -> decoder
    arrow(ax, (2.1, 2.05), (2.55, 2.05))
    ax.text(2.33, 2.55, "$a_{t:t+H}$\n$s_t$", ha="center", fontsize=10.5, color=INK, linespacing=1.15)
    trap(ax, 2.55, 1.45, 0.85, 1.2, True, PURPLE, PURPLE_E)
    ax.text(2.97, 2.05, "$E_\\phi$", ha="center", va="center", fontsize=14, zorder=5)
    arrow(ax, (3.4, 2.05), (3.72, 2.05))
    ax.add_patch(FancyBboxPatch((3.72, 1.7), 0.42, 0.7, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=INK, lw=1.1, zorder=3))
    ax.text(3.93, 2.05, "$z$", ha="center", va="center", fontsize=14, zorder=5)
    ax.text(3.93, 1.48, "8-D", ha="center", va="top", fontsize=9.5, color=MUTED)
    # gaussian prior icon
    xs = np.linspace(-2.5, 2.5, 60)
    ax.plot(3.93 + xs * 0.16, 2.95 + 0.38 * np.exp(-xs ** 2 / 2), color=PURPLE_E, lw=1.3)
    ax.text(3.93, 3.42, "KL to $\\mathcal{N}(0, I)$", ha="center", fontsize=9.5, color=PURPLE_E)
    arrow(ax, (3.93, 2.4), (3.93, 2.9), style="-", ls=(0, (3, 2)), color=PURPLE_E)
    arrow(ax, (4.14, 2.05), (4.46, 2.05))
    trap(ax, 4.46, 1.45, 0.85, 1.2, False, BLUE, BLUE_E)
    ax.text(4.88, 2.05, "$D_\\theta$", ha="center", va="center", fontsize=14, zorder=5)
    arrow(ax, (5.31, 2.05), (5.62, 2.05))
    ax.text(5.72, 2.05, "$\\hat a_{t:t+H}$", ha="left", va="center", fontsize=11)
    # recon loss
    ax.text(3.93, 0.75, "$\\mathcal{L} = \\|a - \\hat a\\|^2 + \\beta\\,\\mathrm{KL}$", ha="center", fontsize=10.5, color=MUTED)
    # ---- online
    ax.add_patch(FancyBboxPatch((6.55, 1.62), 1.3, 0.86, boxstyle="round,pad=0,rounding_size=0.08", fc=ORANGE, ec=ORANGE_E, lw=1.2, zorder=3))
    ax.text(7.2, 2.05, "$\\pi_\\psi(z\\,|\\,s_t)$", ha="center", va="center", fontsize=13, zorder=5)
    ax.text(7.2, 1.42, "PPO policy", ha="center", va="top", fontsize=9.5, color=MUTED)
    arrow(ax, (7.85, 2.05), (8.45, 2.05), "$z_t$", toff=(0, 0.06))
    trap(ax, 8.45, 1.45, 0.85, 1.2, False, BLUE, BLUE_E)
    ax.text(8.87, 2.05, "$D_\\theta$", ha="center", va="center", fontsize=14, zorder=5)
    ax.text(8.87, 1.3, "frozen", ha="center", va="top", fontsize=9.5, color=BLUE_E)
    arrow(ax, (9.3, 2.05), (10.35, 2.05), "$a_{t:t+H}$", toff=(0.0, 0.06))
    sim = crop(f"{FR}/rel_035.png", (0.0, 0.18, 1.0, 1.0))
    h = img(ax, sim, 10.4, 1.25, 2.3, border="#9aa5b1", lw=1)
    ax.text(11.55, 1.25 + h + 0.08, "Adroit hand, 30 actuators", ha="center", fontsize=9.5, color=MUTED)
    # feedback
    ax.add_patch(FancyArrowPatch((11.55, 1.25), (11.55, 0.55), arrowstyle="-", lw=1.2, color=INK, zorder=2))
    ax.add_patch(FancyArrowPatch((11.55, 0.55), (7.2, 0.55), arrowstyle="-", lw=1.2, color=INK, zorder=2))
    ax.add_patch(FancyArrowPatch((7.2, 0.55), (7.2, 1.15), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=INK, zorder=2))
    ax.text(9.3, 0.62, "$s_{t+H}$,  reward", ha="center", va="bottom", fontsize=10.5)
    # copy / freeze
    ax.add_patch(FancyArrowPatch((4.88, 2.68), (8.87, 2.68), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=BLUE_E, ls=(0, (4, 3)),
                                 connectionstyle="arc3,rad=-0.28", zorder=2))
    ax.text(6.95, 3.35, "copy $\\theta$, then freeze", ha="center", fontsize=10, color=BLUE_E)
    fig.savefig(f"{OUT}/fig_method.png", dpi=250, facecolor="white")


# ------------------------------------------------------------------ learning curves
def curves(pattern):
    cs = []
    for d in sorted(glob.glob(pattern)):
        e = pd.read_csv(f"{d}/train.csv").dropna(subset=["eval_success"]).set_index("step").eval_success
        cs.append(e)
    df = pd.concat(cs, axis=1).sort_index().interpolate(limit_area="inside")
    return df.index.values / 1e6, df.values * 100


def fig_curves():
    R = "runs_gpu/{}/relocate/{}/std/s*"
    lines = [("Full joints (30-D)", R.format("week3_sigma", "full_sig0.2"), C_FULL, "-"),
             ("Full joints, action repeat ×4", R.format("week3_repeat", "full_R4"), C_FULLR, "--"),
             ("PCA-8", R.format("week3_sigma", "pca8_sig1.6"), C_PCA, "-"),
             ("VAE-8", R.format("week3_sigma", "vae8std_sig2.7"), C_VAE, "-"),
             ("VAE-8, chunk ×4 (ours)", R.format("week3_chunk", "vae8none_H4"), C_OURS, "-")]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for name, pat, col, ls in lines:
        x, y = curves(pat)
        m, sd = np.nanmean(y, 1), np.nanstd(y, 1)
        ax.plot(x, m, color=col, lw=2.4 if "ours" in name else 1.8, ls=ls, label=name, zorder=3 if "ours" in name else 2)
        ax.fill_between(x, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=col, alpha=0.15, lw=0)
    ax.set_xlim(0, 50), ax.set_ylim(0, 102)
    ax.set_xlabel("environment steps (M)")
    ax.set_ylabel("success rate (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10, handlelength=2.2)
    ax.set_title("Relocate", loc="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_curves.png", dpi=250, facecolor="white")


# ------------------------------------------------------------------ ablations
def cpu(pattern):
    return [json.load(open(f))["cpu_success"] * 100 for f in sorted(glob.glob(pattern + "/cpu_eval.json"))]


def bars(ax, labels, vals, cols, ymax=114):
    for i, (v, c) in enumerate(zip(vals, cols)):
        ax.bar(i, np.mean(v), 0.62, color=c, zorder=2)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=11, color=INK, zorder=3, lw=0)
        ax.text(i, max(np.max(v), np.mean(v)) + 3, f"{np.mean(v):.0f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(len(labels)), labels, fontsize=9.5)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(axis="x", length=0)


def fig_ablation():
    R = "runs_gpu/{}/relocate/{}/std/s*"
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1], wspace=0.28))
    GRAY = "#c8ced6"
    # (a) latent size
    ax = axs[0]
    zs = [2, 4, 8, 16]
    v = [cpu(R.format("week3_vae", f"vae{z}std_b0.001")) for z in zs]
    bars(ax, [f"$z$={z}" for z in zs], v, [GRAY, GRAY, C_VAE, C_VAE])
    ax.set_ylabel("success rate (%)")
    ax.set_title("(a) Latent size (VAE)", loc="left", fontweight="bold", fontsize=11.5)
    # (b) latent type
    ax = axs[1]
    cfg = [("VAE", R.format("week3_vae", "vae8std_b0.001"), C_VAE, 0.95),
           ("sparse AE", R.format("week3_sae", "sae8std_b0"), GRAY, 0.94),
           ("VQ-VAE\ncontinuous", R.format("week3_vq", "vq8std_K512cont"), GRAY, 0.91),
           ("VQ-VAE\nsnapped", R.format("week3_vq", "vq8std_K512"), GRAY, 0.91)]
    bars(ax, [c[0] for c in cfg], [cpu(c[1]) for c in cfg], [c[2] for c in cfg])
    for i, c in enumerate(cfg):
        ax.text(i, -40, f"{c[3]:.2f}", ha="center", fontsize=9.5, color=MUTED)
    ax.text(-0.45, -40, "recon. R²", ha="right", fontsize=9.5, color=MUTED)
    ax.set_title("(b) Latent type, $z$=8", loc="left", fontweight="bold", fontsize=11.5)
    # (c) temporal abstraction
    ax = axs[2]
    cfg = [("1 action\nper $z$", R.format("week3_vae", "vae8none_b0.001"), GRAY),
           ("same action\n×4", R.format("week3_repeat", "vae8none_R4"), GRAY),
           ("chunk of 4\nactions", R.format("week3_chunk", "vae8none_H4"), C_OURS)]
    bars(ax, [c[0] for c in cfg], [cpu(c[1]) for c in cfg], [c[2] for c in cfg])
    ax.set_title("(c) Actions per decision (VAE-8)", loc="left", fontweight="bold", fontsize=11.5)
    fig.subplots_adjust(bottom=0.27, top=0.88, left=0.06, right=0.99)
    fig.savefig(f"{OUT}/fig_ablation.png", dpi=250, facecolor="white")


C_FULLH = "#cc79a7"  # full-joint 4-action chunk (Okabe-Ito reddish purple)


def fig_results():
    """Slide 3: success vs env steps on all four tasks, same six action spaces everywhere (mean +- std, 3 seeds)."""
    R = "runs_gpu/{}/std/s*"
    paths = {
        "relocate": ["week3_sigma/relocate/full_sig0.2", "week3_repeat/relocate/full_R4", "week3_fullchunk/relocate/full_H4",
                     "week3_sigma/relocate/pca8_sig1.6", "week3_sigma/relocate/vae8std_sig2.7", "week3_chunk/relocate/vae8none_H4"],
        "pen": ["week1/pen/full", "week3_pen/pen/full_R4", "week3_fullchunk/pen/full_H4", "week2/pen/pca8", "week2/pen/vae8std",
                "week3_pen/pen/vae8none_H4"]}
    for t in ["door", "hammer"]:
        paths[t] = [f"week3_dh/{t}/full", f"week3_dh/{t}/full_R4", f"week3_fullchunk/{t}/full_H4", f"week3_dh/{t}/pca8",
                    f"week3_dh/{t}/vae8std", f"week3_dh/{t}/vae8none_H4"]
    style = [("Full joints", C_FULL, "-"), ("Full joints, same action ×4", C_FULLR, "--"),
             ("Full joints, chunk of 4 actions", C_FULLH, "-"), ("PCA-8", C_PCA, "-"), ("VAE-8", C_VAE, "-"),
             ("VAE-8, chunk of 4 actions (ours)", C_OURS, "-")]
    fig, axs = plt.subplots(1, 4, figsize=(10.0, 3.3), gridspec_kw=dict(wspace=0.1))
    handles = {}
    for ax, task in zip(axs, ["relocate", "pen", "door", "hammer"]):
        for (lab, col, ls), pat in zip(style, paths[task]):
            x, y = curves(R.format(pat))
            m, sd = np.nanmean(y, 1), np.nanstd(y, 1)
            ours = "ours" in lab
            h, = ax.plot(x, m, color=col, lw=2.6 if ours else 1.6, ls=ls, zorder=3 if ours else 2)
            ax.fill_between(x, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=col, alpha=0.12, lw=0)
            handles[lab] = h
        ax.set_xlim(0, 50), ax.set_ylim(0, 102), ax.set_yticks([0, 25, 50, 75, 100]), ax.set_xticks([0, 25, 50])
        ax.set_title(task.capitalize(), loc="left", fontweight="bold", fontsize=12)
        ax.set_xlabel("env steps (M)", fontsize=10)
        ax.tick_params(labelsize=9.5)
        if task != "relocate":
            ax.set_yticklabels([])
    axs[0].set_ylabel("success rate (%)", fontsize=10)
    order = [s[0] for s in style]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.91, bottom=0.33)
    fig.savefig(f"{OUT}/fig_results.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    fig_task()
    fig_method()
    fig_curves()
    fig_ablation()
    fig_results()
    print("ok")
