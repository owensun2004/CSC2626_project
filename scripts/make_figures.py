"""Every figure and table of the final report (and the slide-deck figures), from the run folders in runs_gpu/.
  python scripts/make_figures.py                 # -> report/figs/*.pdf|png, report/tables/*.tex, report/stats.json
  python scripts/make_figures.py --slides        # also the slide-deck PNGs -> presentation/figs/
Frames for the overview figures are in media/frames/ (scripts/render_frames.py).
"""
import argparse
import glob
import json
import math
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image
from scipy import stats

FR = "media/frames"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False,
                     "pdf.fonttype": 42})
INK, MUTED, GRAY = "#1f2328", "#6b7280", "#c8ced6"
C_FULL, C_FULLR, C_FULLH, C_PCA, C_VAE, C_OURS = "#4b5563", "#9ca3af", "#cc79a7", "#e69f00", "#0072b2", "#d55e00"
TASKS = ["relocate", "pen", "door", "hammer"]

# ---------------------------------------------------------------------------------------------- run registry
# Main comparison (Fig. results / Table main): six action spaces x four tasks, 3 seeds each, std observations.
METHODS = [("full", "Full joints", C_FULL, "-"), ("full_repeat4", "Full joints, same action ×4", C_FULLR, "--"),
           ("full_chunk4", "Full joints, chunk of 4 actions", C_FULLH, "-"), ("pca8", "PCA-8", C_PCA, "-"),
           ("vae8", "VAE-8", C_VAE, "-"), ("ours", "VAE-8, chunk of 4 actions (ours)", C_OURS, "-")]
MAIN = {
    "relocate": dict(full="week3_sigma/relocate/full_sig0.2", full_repeat4="week3_repeat/relocate/full_R4",
                     full_chunk4="week3_fullchunk/relocate/full_H4", pca8="week3_sigma/relocate/pca8_sig1.6",
                     vae8="week3_sigma/relocate/vae8std_sig2.7", ours="week3_chunk/relocate/vae8none_H4"),
    "pen": dict(full="week1/pen/full", full_repeat4="week3_pen/pen/full_R4", full_chunk4="week3_fullchunk/pen/full_H4",
                pca8="week2/pen/pca8", vae8="week2/pen/vae8std", ours="week3_pen/pen/vae8none_H4"),
    **{t: dict(full=f"week3_dh/{t}/full", full_repeat4=f"week3_dh/{t}/full_R4", full_chunk4=f"week3_fullchunk/{t}/full_H4",
               pca8=f"week3_dh/{t}/pca8", vae8=f"week3_dh/{t}/vae8std", ours=f"week3_dh/{t}/vae8none_H4") for t in ["door", "hammer"]},
}


def run_dirs(path):
    return sorted(d for d in glob.glob(f"runs_gpu/{path}/std/s*") if os.path.exists(f"{d}/train.csv"))


def run_args(d):
    if os.path.exists(f"{d}/args.json"):
        return json.load(open(f"{d}/args.json"))
    return pickle.load(open(f"{d}/best.pkl", "rb"))["args"]


def eval_curve(d):
    e = pd.read_csv(f"{d}/train.csv").dropna(subset=["eval_success"])
    return e.step.values / 1e6, e.eval_success.values * 100


def curves(path, grid=None):
    cs = [pd.Series(y, index=x) for x, y in map(eval_curve, run_dirs(path))]
    df = pd.concat(cs, axis=1).sort_index().interpolate(limit_area="inside")
    if grid is not None:
        df = df.reindex(df.index.union(grid)).interpolate(limit_area="inside").loc[grid]
    return df.index.values, df.values


def cpu(path):
    return [json.load(open(f"{d}/cpu_eval.json"))["cpu_success"] * 100 for d in run_dirs(path)]


def per_seed(path):
    """Per-seed sample-efficiency metrics: AUC = mean success over [0, 50M] (%), steps to 80% (M, nan = never)."""
    grid = np.linspace(0, 50, 101)
    out = []
    for d in run_dirs(path):
        x, y = eval_curve(d)
        yi = np.interp(grid, x, y, left=0.0)
        hit = np.where(y >= 80)[0]
        out.append(dict(auc=float(yi.mean()), t80=float(x[hit[0]]) if len(hit) else np.nan,
                        final=json.load(open(f"{d}/cpu_eval.json"))["cpu_success"] * 100))
    return out


# ---------------------------------------------------------------------------------------------- image helpers
def crop(path, box):  # box in fractions (l, t, r, b)
    im = Image.open(path).convert("RGB")
    W, H = im.size
    return np.asarray(im.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H))))


def save(fig, out, name, dpi=300):
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out}/{name}.{ext}", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- figures
def fig_tasks(out):
    """2x2 grid of tasks, each a 3-frame filmstrip of our chunked-VAE policy (CPU simulator)."""
    spec = [("Relocate: move the ball to the target", "rel", [0, 35, 50], (0.06, 0.2, 0.86, 0.911)),
            ("Pen: rotate the pen to the target pose", "pen", [0, 20, 60], (0.05, 0.05, 0.85, 0.761)),
            ("Door: unlatch and open the door", "door", [0, 40, 80], (0.12, 0.0, 0.88, 0.676)),
            ("Hammer: drive the nail into the board", "hammer", [0, 20, 40], (0.27, 0.18, 0.77, 0.624))]
    # every crop is 3:2, so a 7.0 x 2.15 in canvas leaves no gaps between the 2 x (1 x 3) filmstrips
    fig = plt.figure(figsize=(7.0, 2.15))
    outer = fig.add_gridspec(2, 2, wspace=0.04, hspace=0.22, left=0, right=1, bottom=0, top=0.93)
    for k, (title, pre, ts, box) in enumerate(spec):
        inner = outer[k // 2, k % 2].subgridspec(1, 3, wspace=0.03)
        for c, t in enumerate(ts):
            ax = fig.add_subplot(inner[0, c])
            ax.imshow(crop(f"{FR}/{pre}_{t:03d}.png", box), aspect="auto")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.05, 0.07, f"t={t}", transform=ax.transAxes, color="white", fontsize=7.5, fontweight="bold")
            if c == 0:
                ax.set_title(title, loc="left", fontsize=9, color=INK, pad=2)
    save(fig, out, "fig_tasks")


def trap(ax, x, y, w, h, narrow_right, fc, ec):
    d = h * 0.22
    pts = [(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)] if narrow_right else \
        [(x, y + d), (x + w, y), (x + w, y + h), (x, y + h - d)]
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


def fig_method(out, name="fig_method"):
    """Overview: offline (C)VAE over H-action chunks, online PPO through the frozen decoder."""
    REL = (0.0, 0.2, 1.0, 1.0)
    fig = plt.figure(figsize=(10.6, 3.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13), ax.set_ylim(0, 4.3), ax.axis("off")
    PURPLE, PURPLE_E, BLUE, BLUE_E, ORANGE, ORANGE_E = "#efe4fb", "#7b5ea7", "#dcebf8", "#2b6cb0", "#fde7d6", "#c2571a"
    ax.add_patch(FancyBboxPatch((0.1, 0.12), 5.85, 4.05, boxstyle="round,pad=0,rounding_size=0.12", fc="#fbf7ea", ec="#e7dcb3", lw=1))
    ax.add_patch(FancyBboxPatch((6.2, 0.12), 6.7, 4.05, boxstyle="round,pad=0,rounding_size=0.12", fc="#eaf5ee", ec="#bfdcc9", lw=1))
    ax.text(0.3, 3.92, "Offline: learn the action space from demos", fontsize=12, fontweight="bold", color=INK, va="center")
    ax.text(6.4, 3.92, "Online: PPO acts in the latent space", fontsize=12, fontweight="bold", color=INK, va="center")
    for i, k in enumerate(["00", "30", "55"]):
        img(ax, crop(f"{FR}/demo_e3_{k}.png", REL), 0.3 + i * 0.13, 1.55 - i * 0.16, 1.45, z=3 + i)
    ax.text(1.08, 0.8, "demos $\\{(s_t, a_t)\\}$", ha="center", fontsize=10.5, color=INK)
    arrow(ax, (2.1, 2.05), (2.55, 2.05))
    ax.text(2.33, 2.55, "$a_{t:t+H}$\n$c_t$", ha="center", fontsize=10.5, color=INK, linespacing=1.15)
    trap(ax, 2.55, 1.45, 0.85, 1.2, True, PURPLE, PURPLE_E)
    ax.text(2.97, 2.05, "$E_\\phi$", ha="center", va="center", fontsize=14, zorder=5)
    arrow(ax, (3.4, 2.05), (3.72, 2.05))
    ax.add_patch(FancyBboxPatch((3.72, 1.7), 0.42, 0.7, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=INK, lw=1.1, zorder=3))
    ax.text(3.93, 2.05, "$z$", ha="center", va="center", fontsize=14, zorder=5)
    ax.text(3.93, 1.48, "8-D", ha="center", va="top", fontsize=9.5, color=MUTED)
    xs = np.linspace(-2.5, 2.5, 60)
    ax.plot(3.93 + xs * 0.16, 2.95 + 0.38 * np.exp(-xs ** 2 / 2), color=PURPLE_E, lw=1.3)
    ax.text(3.93, 3.42, "KL to $\\mathcal{N}(0, I)$", ha="center", fontsize=9.5, color=PURPLE_E)
    arrow(ax, (3.93, 2.4), (3.93, 2.9), style="-", ls=(0, (3, 2)), color=PURPLE_E)
    arrow(ax, (4.14, 2.05), (4.46, 2.05))
    trap(ax, 4.46, 1.45, 0.85, 1.2, False, BLUE, BLUE_E)
    ax.text(4.88, 2.05, "$D_\\theta$", ha="center", va="center", fontsize=14, zorder=5)
    arrow(ax, (5.31, 2.05), (5.62, 2.05))
    ax.text(5.72, 2.05, "$\\hat a_{t:t+H}$", ha="left", va="center", fontsize=11)
    ax.text(3.93, 0.75, "$\\mathcal{L} = \\|a - \\hat a\\|^2 + \\beta\\,\\mathrm{KL}$", ha="center", fontsize=10.5, color=MUTED)
    ax.add_patch(FancyBboxPatch((6.55, 1.62), 1.3, 0.86, boxstyle="round,pad=0,rounding_size=0.08", fc=ORANGE, ec=ORANGE_E, lw=1.2, zorder=3))
    ax.text(7.2, 2.05, "$\\pi_\\psi(z\\,|\\,s_t)$", ha="center", va="center", fontsize=13, zorder=5)
    ax.text(7.2, 1.42, "PPO policy", ha="center", va="top", fontsize=9.5, color=MUTED)
    arrow(ax, (7.85, 2.05), (8.45, 2.05), "$z_t$", toff=(0, 0.06))
    trap(ax, 8.45, 1.45, 0.85, 1.2, False, BLUE, BLUE_E)
    ax.text(8.87, 2.05, "$D_\\theta$", ha="center", va="center", fontsize=14, zorder=5)
    ax.text(8.87, 1.3, "frozen", ha="center", va="top", fontsize=9.5, color=BLUE_E)
    arrow(ax, (9.3, 2.05), (10.35, 2.05), "$a_{t:t+H}$", toff=(0.0, 0.06))
    h = img(ax, crop(f"{FR}/rel_035.png", (0.0, 0.18, 1.0, 1.0)), 10.4, 1.25, 2.3, border="#9aa5b1", lw=1)
    ax.text(11.55, 1.25 + h + 0.08, "Adroit hand, 24–30 actuators", ha="center", fontsize=9.5, color=MUTED)
    ax.add_patch(FancyArrowPatch((11.55, 1.25), (11.55, 0.55), arrowstyle="-", lw=1.2, color=INK, zorder=2))
    ax.add_patch(FancyArrowPatch((11.55, 0.55), (7.2, 0.55), arrowstyle="-", lw=1.2, color=INK, zorder=2))
    ax.add_patch(FancyArrowPatch((7.2, 0.55), (7.2, 1.15), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=INK, zorder=2))
    ax.text(9.3, 0.62, "$s_{t+H}$,  $\\sum_k \\gamma^k r_{t+k}$", ha="center", va="bottom", fontsize=10.5)
    ax.add_patch(FancyArrowPatch((4.88, 2.68), (8.87, 2.68), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=BLUE_E, ls=(0, (4, 3)),
                                 connectionstyle="arc3,rad=-0.28", zorder=2))
    ax.text(6.95, 3.35, "copy $\\theta$, then freeze", ha="center", fontsize=10, color=BLUE_E)
    save(fig, out, name, dpi=250)


def fig_results(out, name="fig_results", width=10.0):
    """Success vs env steps on all four tasks, same six action spaces (mean +- std over 3 seeds)."""
    fig, axs = plt.subplots(1, 4, figsize=(width, 3.3), gridspec_kw=dict(wspace=0.1))
    handles = {}
    for ax, task in zip(axs, TASKS):
        for key, lab, col, ls in METHODS:
            x, y = curves(MAIN[task][key])
            m, sd = np.nanmean(y, 1), np.nanstd(y, 1)
            ours = key == "ours"
            handles[lab], = ax.plot(x, m, color=col, lw=2.6 if ours else 1.6, ls=ls, zorder=3 if ours else 2)
            ax.fill_between(x, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=col, alpha=0.12, lw=0)
        ax.set_xlim(0, 50), ax.set_ylim(0, 102), ax.set_yticks([0, 25, 50, 75, 100]), ax.set_xticks([0, 25, 50])
        ax.set_title(task.capitalize(), loc="left", fontweight="bold", fontsize=12)
        ax.set_xlabel("env steps (M)", fontsize=10)
        ax.tick_params(labelsize=9.5)
        if task != "relocate":
            ax.set_yticklabels([])
    axs[0].set_ylabel("success rate (%)", fontsize=10)
    order = [m[1] for m in METHODS]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handlelength=2.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.91, bottom=0.33)
    save(fig, out, name)


def bars(ax, labels, vals, cols, ymax=114, fs=9.5):
    for i, (v, c) in enumerate(zip(vals, cols)):
        ax.bar(i, np.mean(v), 0.62, color=c, zorder=2)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=10, color=INK, zorder=3, lw=0)
        ax.text(i, max(np.max(v), np.mean(v)) + 3, f"{np.mean(v):.0f}", ha="center", va="bottom", fontsize=fs, color=INK)
    ax.set_xticks(range(len(labels)), labels, fontsize=fs)
    ax.set_ylim(0, ymax), ax.set_yticks([0, 50, 100])
    ax.tick_params(axis="x", length=0)


def fig_ablation(out, name="fig_ablation", report=True):
    """Relocate ablations at sigma = 1 (3 seeds; bars = mean CPU success, dots = seeds)."""
    R = "{}/relocate/{}"
    n = 4 if report else 3
    ratios = [1, 1.15, 1.25, 1] if report else [1, 1.25, 1]
    fig, axs = plt.subplots(1, n, figsize=(11.5 if report else 12, 3.0 if report else 3.3),
                            gridspec_kw=dict(width_ratios=ratios, wspace=0.22 if report else 0.28))
    k = 0
    ax = axs[k]
    zs = [2, 4, 8, 16]
    bars(ax, [f"$z$={z}" for z in zs], [cpu(R.format("week3_vae", f"vae{z}std_b0.001")) for z in zs], [GRAY, GRAY, C_VAE, C_VAE])
    ax.set_ylabel("success rate (%)")
    ax.set_title("(a) Latent size (VAE)", loc="left", fontweight="bold", fontsize=11.5)
    if report:
        k += 1
        ax = axs[k]
        cfg = [("none", "none"), ("hand", "hand"), ("std\nobs", "std"), ("priv.\nstate", "priv")]
        bars(ax, [c[0] for c in cfg], [cpu(R.format("week3_vae", f"vae8{c[1]}_b0.001")) for c in cfg],
             [C_VAE if c[1] in ("none", "std") else GRAY for c in cfg])
        ax.set_title("(b) Decoder input, $z$=8", loc="left", fontweight="bold", fontsize=11.5)
    k += 1
    ax = axs[k]
    cfg = [("VAE", R.format("week3_vae", "vae8std_b0.001"), C_VAE, "metrics_std.json"),
           ("sparse AE", R.format("week3_sae", "sae8std_b0"), GRAY, None),
           ("VQ-VAE\ncontinuous", R.format("week3_vq", "vq8std_K512cont"), GRAY, None),
           ("VQ-VAE\nsnapped", R.format("week3_vq", "vq8std_K512"), GRAY, None)]
    r2 = [recon_r2("vae", "std", 8, 0.001), recon_r2("sae", "std", 8, 0.0, f="metrics_std_sae.json"),
          recon_r2("vq", "std", 8, 0.25, f="metrics_std_K512_vq.json"), recon_r2("vq", "std", 8, 0.25, f="metrics_std_K512_vq.json")]
    bars(ax, [c[0] for c in cfg], [cpu(c[1]) for c in cfg], [c[2] for c in cfg])
    for i, v in enumerate(r2):
        ax.text(i, -40, f"{v:.2f}", ha="center", fontsize=9.5, color=MUTED)
    ax.text(-0.45, -40, "recon. R²", ha="right", fontsize=9.5, color=MUTED)
    ax.set_title(f"({'bc'[report]}) Latent type, $z$=8", loc="left", fontweight="bold", fontsize=11.5)
    k += 1
    ax = axs[k]
    cfg = [("1 action\nper $z$", R.format("week3_vae", "vae8none_b0.001"), GRAY),
           ("same action\n×4", R.format("week3_repeat", "vae8none_R4"), GRAY),
           ("chunk of 4\nactions", R.format("week3_chunk", "vae8none_H4"), C_OURS)]
    bars(ax, [c[0] for c in cfg], [cpu(c[1]) for c in cfg], [c[2] for c in cfg])
    ax.set_title(f"({'cd'[report]}) Actions per decision", loc="left", fontweight="bold", fontsize=11.5)
    fig.subplots_adjust(bottom=0.27, top=0.88, left=0.05, right=0.99)
    save(fig, out, name, dpi=250)


def fig_sigma(out):
    """Relocate: final success vs initial exploration noise sigma, scratch vs BC-initialized policy mean."""
    sig = [0.2, 0.37, 0.6, 1.0, 1.6, 2.7]
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for key, lab, col in [("full", "Full joints", C_FULL), ("pca8", "PCA-8", C_PCA), ("vae8std", "VAE-8", C_VAE)]:
        for bc, ls, mk in [(False, "-", "o"), (True, "--", "s")]:
            xs, ms, sds = [], [], []
            for s in sig:
                p = f"week3_sigma/relocate/{key}{'+bc' if bc else ''}_sig{s}"
                v = cpu(p) if run_dirs(p) else []
                if v:
                    xs.append(s), ms.append(np.mean(v)), sds.append(np.std(v))
            ax.errorbar(xs, ms, yerr=sds, color=col, ls=ls, marker=mk, ms=3.5, lw=1.4, capsize=2, elinewidth=0.8,
                        label=f"{lab}{' + BC init' if bc else ''}", mfc="white" if bc else col)
    ax.set_xscale("log"), ax.set_xticks(sig, ["0.2", "0.37", "0.6", "1", "1.6", "2.7"], fontsize=8.5)
    ax.minorticks_off()
    ax.set_ylim(-3, 105), ax.set_yticks([0, 50, 100]), ax.tick_params(labelsize=8.5)
    ax.set_xlabel("initial policy std $\\sigma$", fontsize=9.5), ax.set_ylabel("success rate (%)", fontsize=9.5)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.2)
    save(fig, out, "fig_sigma")


def recon_r2(kind, cond, dim, beta, chunk=1, f=None, key="r2"):
    f = f or f"metrics_{cond}.json"
    for m in json.load(open(f"reps/relocate/{f}")):
        if m["kind"] == kind and m["cond"] == cond and m["dim"] == dim and (beta is None or abs(m["beta"] - beta) < 1e-12) \
                and m.get("chunk", 1) in (chunk, None):
            return m[key]
    raise KeyError((kind, cond, dim, beta, chunk, f))


def recon_points():
    """(label, family, held-out R^2, per-seed CPU success) for every relocate action space trained at sigma = 1."""
    pts = []
    for z in [2, 4, 8, 16]:
        for c in ["none", "hand", "std", "priv"]:
            p = f"week3_vae/relocate/vae{z}{c}_b0.001"
            if run_dirs(p):
                pts.append((f"VAE z{z} {c}", "VAE", recon_r2("vae", c, z, 0.001), cpu(p)))
    for b in [0.0001, 0.01, 0.1]:
        pts.append((f"VAE β{b}", "VAE", recon_r2("vae", "std", 8, b), cpu(f"week3_vae/relocate/vae8std_b{b}")))
    for tag, f in [("L2", "metrics_std_L2.json"), ("L5", "metrics_std_L5.json"), ("w128", "metrics_std_w128.json"),
                   ("w512", "metrics_std_w512.json"), ("w1024", "metrics_std_w1024.json")]:
        pts.append((f"VAE {tag}", "VAE", json.load(open(f"reps/relocate/{f}"))[0]["r2"], cpu(f"week3_arch/relocate/vae8std_{tag}")))
    for z in [8, 16]:
        for c in ["none", "std"]:
            for H in [4, 8]:
                r2 = [m["r2"] for m in json.load(open(f"reps/relocate/metrics_none-std_H{H}.json")) if m["cond"] == c and m["dim"] == z][0]
                pts.append((f"chunk z{z} {c} H{H}", "VAE chunk", r2, cpu(f"week3_chunk/relocate/vae{z}{c}_H{H}")))
    for lam in ["0", "0.0001", "0.001", "0.01"]:
        pts.append((f"SAE λ{lam}", "sparse AE", recon_r2("sae", "std", 8, float(lam), f="metrics_std_sae.json"),
                    cpu(f"week3_sae/relocate/sae8std_b{lam}")))
    for K, cont in [(512, ""), (512, "cont"), (64, "")]:
        pts.append((f"VQ K{K}{cont}", "VQ-VAE", json.load(open(f"reps/relocate/metrics_std_K{K}_vq.json"))[0]["r2"],
                    cpu(f"week3_vq/relocate/vq8std_K{K}{cont}")))
    lin = json.load(open("reps/relocate/metrics_linear_linear.json"))
    pts.append(("PCA-8", "PCA / DCT", [m["r2"] for m in lin if m["kind"] == "pca" and m["dim"] == 8][0], cpu("week3_sigma/relocate/pca8_sig1.0")))
    pts.append(("DCT-8", "PCA / DCT", [m["r2"] for m in lin if m["kind"] == "dct" and m["dim"] == 8][0], cpu("week2/relocate/dct8")))
    return pts


def fig_recon(out):
    pts = recon_points()
    fam = {"VAE": C_VAE, "VAE chunk": C_OURS, "sparse AE": "#009e73", "VQ-VAE": "#cc79a7", "PCA / DCT": C_PCA}
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    for f, col in fam.items():
        P = [p for p in pts if p[1] == f]
        ax.errorbar([p[2] for p in P], [np.mean(p[3]) for p in P], yerr=[np.std(p[3]) for p in P], fmt="o", ms=4, color=col,
                    elinewidth=0.7, capsize=0, label=f, alpha=0.9)
    r2 = np.array([p[2] for p in pts])
    sr = np.array([np.mean(p[3]) for p in pts])
    rho, pv = stats.spearmanr(r2, sr)
    rho_h, pv_h = stats.spearmanr(r2[r2 > 0.85], sr[r2 > 0.85])
    ax.set_xlabel("held-out reconstruction $R^2$", fontsize=9.5), ax.set_ylabel("success rate (%)", fontsize=9.5)
    ax.set_ylim(-5, 105), ax.set_yticks([0, 50, 100]), ax.tick_params(labelsize=8.5)
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f} (p = {pv:.2f})\nR² > 0.85 only: ρ = {rho_h:.2f}", transform=ax.transAxes,
            fontsize=7.5, va="top", color=INK)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
    save(fig, out, "fig_recon")
    return dict(n=len(pts), spearman_rho=float(rho), spearman_p=float(pv), spearman_rho_r2_gt_0_85=float(rho_h),
                spearman_p_r2_gt_0_85=float(pv_h), points=[dict(label=p[0], family=p[1], r2=p[2], success=p[3]) for p in pts])


def task_r2(task, kind, cond, dim, chunk=1, beta=0.001):
    """Held-out R^2 of one representation from reps/<task>/metrics_*.json."""
    for f in sorted(glob.glob(f"reps/{task}/metrics_*.json")):
        if any(k in f for k in ["_w", "_L", "_sae", "_vq"]):  # architecture / latent-type ablations
            continue
        for m in json.load(open(f)):
            if m["kind"] == kind and m["cond"] == cond and m["dim"] == dim and (m.get("chunk") or 1) == chunk \
                    and (kind != "vae" or abs(m["beta"] - beta) < 1e-12):
                return m["r2"]
    return float("nan")


def fig_recon_dims(out):
    """Held-out R^2 vs latent size for PCA, DCT and VAEs on relocate and pen (the tasks with full sweeps)."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, t in zip(axs, ["relocate", "pen"]):
        lin = json.load(open(f"reps/{t}/metrics_linear_linear.json"))
        for kind, lab, col, ls in [("pca", "PCA", C_PCA, "-"), ("dct", "DCT", "#009e73", "-")]:
            P = sorted((m["dim"], m["r2"]) for m in lin if m["kind"] == kind)
            ax.plot(*zip(*P), color=col, ls=ls, lw=1.5, marker="o", ms=2.5, label=lab)
        for cond, lab, col, ls in [("none", "VAE, unconditional", C_VAE, "--"), ("std", "VAE, std-conditioned", C_VAE, "-")]:
            P = [(z, task_r2(t, "vae", cond, z)) for z in [2, 4, 6, 8, 12, 16]]
            ax.plot(*zip(*P), color=col, ls=ls, lw=1.5, marker="s", ms=3, mfc="white" if cond == "none" else col, label=lab)
        Z = [z for z in [8, 16] if not math.isnan(task_r2(t, "vae", "none", z, chunk=4))]
        ax.plot(Z, [task_r2(t, "vae", "none", z, chunk=4) for z in Z], ls="none", marker="*", ms=9, color=C_OURS,
                label="chunked VAE ($H$=4, ours)")
        ax.axvline(8, color=GRAY, lw=0.8, zorder=0)
        ax.set_title(t.capitalize(), loc="left", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("latent size $d_z$ (PCA/DCT: $k$)", fontsize=9), ax.set_xticks([1, 2, 4, 8, 12, 16, 20])
        ax.set_ylim(0, 1.0), ax.tick_params(labelsize=8.5)
    axs[0].set_ylabel("held-out $R^2$", fontsize=9.5)
    axs[1].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig_recon_dims")


# transitions in the 25 D4RL human demonstrations per task (len of data/<task>_human.npz["actions"]); fixed, so stored here
# so that the table builds without the processed demos
DEMO_TRANSITIONS = dict(relocate=9942, pen=5000, door=6729, hammer=11310)


def table_tasks(out):
    """Task summary and held-out R^2 of the three learned/linear 8-D representations of the main comparison."""
    ACTS, OBS, SUCC = dict(relocate=30, pen=24, door=28, hammer=26), dict(relocate=39, pen=45, door=39, hammer=46), \
        dict(relocate=25, pen=20, door=25, hammer=25)
    rows = []
    for t in TASKS:
        n = DEMO_TRANSITIONS[t]
        r = [task_r2(t, "pca", "none", 8), task_r2(t, "vae", "std", 8), task_r2(t, "vae", "none", 8, chunk=4)]
        rows.append(f"{t.capitalize()} & {ACTS[t]} & {OBS[t]} & {n/1000:.1f}k & $>${SUCC[t]} & " + " & ".join(f"{v:.3f}" for v in r) + r" \\")
    tex = "\n".join([r"\begin{tabular}{lrrrrrrr}", r"\toprule",
                     r" & & & demo & success & \multicolumn{3}{c}{held-out $R^2$} \\ \cmidrule(lr){6-8}",
                     r"Task & act. & obs. & trans. & steps & PCA-8 & VAE-8 & ours \\", r"\midrule", *rows, r"\bottomrule",
                     r"\end{tabular}"])
    open(f"{out}/tasks.tex", "w").write(tex + "\n")


# ---------------------------------------------------------------------------------------------- tables / stats
def fmt(v, d=0):
    return f"{np.mean(v):.{d}f}\\,$\\pm$\\,{np.std(v):.{d}f}"


def table_main(out):
    """Final success, AUC, steps to 80% per task x method, plus Welch t-tests of AUC: ours vs each baseline."""
    S = {t: {k: per_seed(p) for k, p in MAIN[t].items()} for t in TASKS}
    js = {}
    rows = []
    for key, lab, _, _ in METHODS:
        cells = []
        for t in TASKS:
            s = S[t][key]
            fin, auc, t80 = [x["final"] for x in s], [x["auc"] for x in s], [x["t80"] for x in s]
            n_never = int(np.sum(np.isnan(t80)))
            t80s = "--" if n_never == len(t80) else f"{np.nanmedian(t80):.0f}" + ("$^\\dagger$" if n_never else "")
            js.setdefault(t, {})[key] = dict(final=fin, auc=auc, t80=t80, sigma=[round(math.exp(run_args(d)["init_logstd"]), 3)
                                                                           for d in run_dirs(MAIN[t][key])])
            cells.append((fin, auc, t80s))
        rows.append((key, lab, cells))
    # bold the best AUC per task
    best_auc = {t: max(METHODS, key=lambda m: np.mean(js[t][m[0]]["auc"]))[0] for t in TASKS}
    lines = []
    for key, lab, cells in rows:
        lab_tex = lab.replace("×", "$\\times$").replace(" (ours)", " (ours)")
        if key == "ours":
            lab_tex = f"\\textbf{{{lab_tex}}}"
        parts = []
        for t, (fin, auc, t80s) in zip(TASKS, cells):
            a = fmt(auc)
            if best_auc[t] == key:
                a = f"\\textbf{{{np.mean(auc):.0f}}}\\,$\\pm$\\,{np.std(auc):.0f}"
            parts.append(f"{fmt(fin)} & {a} & {t80s}")
        lines.append(f"{lab_tex} & " + " & ".join(parts) + " \\\\")
    tests = {}
    for t in TASKS:
        for key, *_ in METHODS:
            if key == "ours":
                continue
            r = stats.ttest_ind(js[t]["ours"]["auc"], js[t][key]["auc"], equal_var=False)
            tests.setdefault(t, {})[key] = dict(t=float(r.statistic), p=float(r.pvalue),
                                                diff=float(np.mean(js[t]["ours"]["auc"]) - np.mean(js[t][key]["auc"])))
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{t.capitalize()}}}" for t in TASKS)
    sub = " & ".join(["final & AUC & $T_{80}$"] * 4)
    cm = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4))
    tex = ("\\begin{tabular}{l" + "rrr" * 4 + "}\n\\toprule\n & " + head + " \\\\\n" + cm + "\n Action space & " + sub +
           " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(f"{out}/main.tex", "w").write(tex)
    # significance table: ours vs each baseline, AUC difference and Welch p
    pl = []
    for key, lab, *_ in METHODS[:-1]:
        cells = []
        for t in TASKS:
            r = tests[t][key]
            star = "*" if r["p"] < 0.05 else ""
            cells.append(f"{r['diff']:+.0f} ({r['p']:.3f}){star}")
        pl.append(lab.replace("×", "$\\times$") + " & " + " & ".join(cells) + " \\\\")
    tex2 = ("\\begin{tabular}{lrrrr}\n\\toprule\nOurs vs. & " + " & ".join(t.capitalize() for t in TASKS) +
            " \\\\\n\\midrule\n" + "\n".join(pl) + "\n\\bottomrule\n\\end{tabular}\n")
    open(f"{out}/significance.tex", "w").write(tex2)
    return dict(main=js, welch_auc_ours_vs=tests)


def table_validation(out):
    """GPU (MJX-Warp) vs CPU (gymnasium-robotics MuJoCo) equivalence for all four tasks."""
    rows = []
    for t in TASKS:
        v = json.load(open(f"media/validate_{t}.json"))
        if t in ("relocate", "pen"):
            obs, rew = v["B_one_step"]["std_obs_err"]["median"], v["B_one_step"]["reward_err"]["median"]
            c = v["C_open_loop_replay"]
            sc, sg = c.get("cpu_success", c.get("success_cpu")), c.get("gpu_success", c.get("success_gpu"))
            corr = c.get("return_corr", c.get("per_episode_return_corr"))
        else:
            obs, rew = v["B_obs"]["median"], v["B_rew"]["median"]
            sc, sg, corr = v["C_success_cpu"], v["C_success_gpu"], v["C_return_corr"]
        rows.append(f"{t.capitalize()} & {obs:.0e} & {rew:.0e} & {100 * sc:.0f} / {100 * sg:.0f} & {corr:.4f} \\\\")
    tex = ("\\begin{tabular}{lcccc}\n\\toprule\nTask & obs err. & reward err. & replay success CPU / GPU (\\%) & return corr. \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(f"{out}/validation.tex", "w").write(tex)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="report")
    p.add_argument("--slides", action="store_true", help="also write the slide-deck PNGs to presentation/figs")
    a = p.parse_args()
    figs, tabs = f"{a.out}/figs", f"{a.out}/tables"
    os.makedirs(figs, exist_ok=True), os.makedirs(tabs, exist_ok=True)
    fig_method(figs)
    fig_tasks(figs)
    fig_results(figs, width=10.0)
    fig_ablation(figs, report=True)
    fig_sigma(figs)
    st = dict(recon_vs_success=fig_recon(figs))
    fig_recon_dims(figs)
    table_tasks(tabs)
    st.update(table_main(tabs))
    table_validation(tabs)
    json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1, default=float)
    if a.slides:
        os.makedirs("presentation/figs", exist_ok=True)
        fig_method("presentation/figs")
        fig_results("presentation/figs")
        fig_ablation("presentation/figs", report=False)
    print("ok")


if __name__ == "__main__":
    main()
