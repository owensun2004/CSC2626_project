"""Week 3 figures (relocate, std obs).
  python -m latact.plots_week3          -> media/w3_sigma_sweep.png, media/w3_sigma_curves.png, media/w3_vae_variants.png,
                                           media/w3_chunk_arch_sae.png, media/w3_repeat_vq.png,
                                           media/w3_summary.json
Success = CPU MuJoCo eval (50 deterministic episodes) of the best GPU checkpoint; dots = seeds.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SIG = ["0.2", "0.37", "0.6", "1.0", "1.6", "2.7"]
REPS = [("full", "Full joints (30-D)", BLUE), ("pca8", "PCA-8", ORANGE), ("vae8std", "VAE-8 (decoder sees std obs)", AQUA)]
CONDS = [("none", "none", BLUE), ("hand", "hand joints", ORANGE), ("std", "std obs", AQUA), ("priv", "privileged", YELLOW)]
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def runs(pattern):
    """seed -> dict(cpu, gpu, csv) for finished runs matching the glob of run dirs."""
    out = {}
    for d in sorted(glob.glob(pattern)):
        if not os.path.exists(f"{d}/cpu_eval.json"):
            continue
        e = pd.read_csv(f"{d}/train.csv")
        e = e[e.eval_success.notna()]
        out[d] = dict(cpu=json.load(open(f"{d}/cpu_eval.json"))["cpu_success"], gpu=float(e.eval_success.iloc[-3:].mean()),
                      csv=f"{d}/train.csv")
    return out


def pts(ax, x, vals, color, label, jitter=0.0):
    vals = np.asarray(vals)
    if len(vals) == 0:
        return np.nan
    ax.scatter(np.full(len(vals), x) * (1 + jitter), vals * 100, s=22, color=color, alpha=0.55, lw=0, zorder=3)
    return vals.mean() * 100


def sigma_sweep(summ):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    xs = [float(s) for s in SIG]
    for ax, bc in zip(axs, ["", "+bc"]):
        for k, (rep, lab, col) in enumerate(REPS):
            means = []
            for s, x in zip(SIG, xs):
                r = runs(f"runs_gpu/week3_sigma/relocate/{rep}{bc}_sig{s}/std/s*")
                v = [q["cpu"] for q in r.values()]
                summ.setdefault("sigma", {})[f"{rep}{bc}_sig{s}"] = v
                means.append(pts(ax, x, v, col, lab, jitter=(k - 1) * 0.03))
            ax.plot(np.array(xs) * (1 + (k - 1) * 0.03), means, "-", color=col, lw=2, label=lab, zorder=2)
            ax.scatter(np.array(xs) * (1 + (k - 1) * 0.03), means, s=60, color=col, edgecolor="white", lw=1.5, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"σ={s}" for s in SIG])
        ax.minorticks_off()
        ax.set_ylim(-3, 103)
        ax.set_title("PPO from scratch" if not bc else "PPO initialised with BC on demos")
        ax.set_xlabel("initial exploration noise σ (std of the Gaussian over the policy output)")
    axs[0].set_ylabel("relocate success (%)  — CPU eval")
    axs[0].legend(loc="upper left")
    fig.suptitle("Fair comparison: each action space at every exploration noise  (line = mean, dots = seeds)", x=0.01,
                 ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("media/w3_sigma_sweep.png", dpi=130)


def sigma_curves():
    cmap = plt.get_cmap("Blues")
    shades = {s: cmap(0.3 + 0.7 * i / (len(SIG) - 1)) for i, s in enumerate(SIG)}
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True, sharey=True)
    for i, bc in enumerate(["", "+bc"]):
        for j, (rep, lab, _) in enumerate(REPS):
            ax = axs[i, j]
            for s in SIG:
                r = runs(f"runs_gpu/week3_sigma/relocate/{rep}{bc}_sig{s}/std/s*")
                if not r:
                    continue
                piv = pd.concat([pd.read_csv(q["csv"]).dropna(subset=["eval_success"]).set_index("step").eval_success
                                 for q in r.values()], axis=1).sort_index().interpolate(limit_area="inside")
                ax.plot(piv.index / 1e6, piv.mean(axis=1) * 100, color=shades[s], lw=2, label=f"σ={s} (n={piv.shape[1]})")
                ax.fill_between(piv.index / 1e6, piv.min(axis=1) * 100, piv.max(axis=1) * 100, color=shades[s], alpha=0.12)
            ax.set_title(f"{lab}{'  + BC' if bc else ''}")
            ax.legend(loc="upper left", fontsize=8)
            if i == 1:
                ax.set_xlabel("env steps (M)")
            if j == 0:
                ax.set_ylabel("GPU eval success (%)")
    fig.suptitle("Learning curves per noise level (line = mean, band = min–max over seeds)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("media/w3_sigma_curves.png", dpi=120)


def vae_variants(summ):
    met = {}
    for f in glob.glob("reps/relocate/metrics_*.json"):
        for r in json.load(open(f)):
            if (r.get("chunk", 1), r.get("hidden", 256), r.get("layers", 3)) == (1, 256, 3) and r["kind"] == "vae":
                met[(r["dim"], r["cond"], round(r["beta"], 6))] = r["r2"]

    def succ(z, c, b):
        r = runs(f"runs_gpu/week3_vae/relocate/vae{z}{c}_b{b}/std/s*")
        v = [q["cpu"] for q in r.values()]
        summ.setdefault("vae", {})[f"vae{z}{c}_b{b}"] = v
        return v

    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), gridspec_kw=dict(height_ratios=[2.2, 1]))
    # (a) latent size
    Z = [2, 4, 8, 16]
    for row, getter, ylab in [(0, None, "relocate success (%)"), (1, "r2", "demo recon. R²")]:
        ax = axs[row, 0]
        if row == 0:
            m = [pts(ax, i, succ(z, "std", "0.001"), AQUA, "") for i, z in enumerate(Z)]
            ax.plot(range(4), m, "-o", color=AQUA, lw=2, ms=7, mec="white", mew=1.5)
        else:
            ax.plot(range(4), [met.get((z, "std", 0.001), np.nan) for z in Z], "-o", color=INK2, lw=2, ms=6)
        ax.set_xticks(range(4), [f"z={z}" for z in Z])
        ax.set_ylabel(ylab)
    axs[0, 0].set_title("(a) latent size  (decoder sees std obs, β=1e-3)")
    # (b) beta
    B = ["0.0001", "0.001", "0.01", "0.1"]
    m = [pts(axs[0, 1], i, succ(8, "std", b), AQUA, "") for i, b in enumerate(B)]
    axs[0, 1].plot(range(4), m, "-o", color=AQUA, lw=2, ms=7, mec="white", mew=1.5)
    axs[1, 1].plot(range(4), [met.get((8, "std", float(b)), np.nan) for b in B], "-o", color=INK2, lw=2, ms=6)
    for ax in axs[:, 1]:
        ax.set_xticks(range(4), [f"β={float(b):g}" for b in B])
    axs[0, 1].set_title("(b) KL weight β  (z=8, std obs)")
    # (c) decoder conditioning x size
    for k, (c, lab, col) in enumerate(CONDS):
        for row in [0, 1]:
            ax = axs[row, 2]
            xs = np.arange(3) + (k - 1.5) * 0.2
            if row == 0:
                vals = [succ(z, c, "0.001") for z in [4, 8, 16]]
                mean = [np.mean(v) * 100 if v else np.nan for v in vals]
                ax.bar(xs, mean, 0.18, color=col, label=lab, zorder=2)
                for x, v in zip(xs, vals):
                    ax.scatter([x] * len(v), np.array(v) * 100, s=12, color=INK, zorder=3, lw=0)
            else:
                ax.bar(xs, [met.get((z, c, 0.001), np.nan) for z in [4, 8, 16]], 0.18, color=col, zorder=2)
            ax.set_xticks(range(3), ["z=4", "z=8", "z=16"])
            ax.set_xlim(-0.5, 2.5)
    axs[0, 2].set_title("(c) what the decoder sees  (β=1e-3)")
    axs[0, 2].legend(title="decoder input", fontsize=8, title_fontsize=8, loc="upper left")
    for ax in axs[0]:
        ax.set_ylim(-3, 103)
    for ax in axs[1]:
        ax.set_ylim(0.85, 1.0)
    axs[0, 0].set_ylabel("relocate success (%)  — CPU eval")
    fig.suptitle("VAE variants  (PPO at σ=1, top: RL success, dots = seeds;  bottom: how well the decoder rebuilds held-out demo actions)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("media/w3_vae_variants.png", dpi=120)


def _curve(pattern):
    r = runs(pattern)
    if not r:
        return None
    return pd.concat([pd.read_csv(q["csv"]).dropna(subset=["eval_success"]).set_index("step").eval_success for q in r.values()],
                     axis=1).sort_index().interpolate(limit_area="inside")


def chunk_arch(summ):
    """(a) success vs action-chunk length, (b) learning curves per chunk length, (c) VAE MLP size, (d) sparse AE."""
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.4))
    R = "runs_gpu/week3_{}/relocate/{}/std/s*"
    cfg = [(8, "std", AQUA), (8, "none", BLUE), (16, "std", ORANGE), (16, "none", YELLOW)]
    ax = axs[0, 0]
    for k, (z, c, col) in enumerate(cfg):
        pats = [R.format("vae", f"vae{z}{c}_b0.001")] + [R.format("chunk", f"vae{z}{c}_H{h}") for h in [4, 8]]
        vals = [[q["cpu"] for q in runs(p_).values()] for p_ in pats]
        for h, v in zip([1, 4, 8], vals):
            summ.setdefault("chunk", {})[f"vae{z}{c}_H{h}"] = v
        xs = np.arange(3) + (k - 1.5) * 0.06
        for x, v in zip(xs, vals):
            ax.scatter([x] * len(v), np.array(v) * 100, s=16, color=col, alpha=0.5, lw=0, zorder=3)
        ax.plot(xs, [np.mean(v) * 100 if v else np.nan for v in vals], "-o", color=col, lw=2, ms=7, mec="white", mew=1.5,
                label=f"z={z}, decoder sees {'nothing' if c == 'none' else 'std obs'}", zorder=4)
    ax.set_xticks(range(3), ["1 (per step)", "4", "8"])
    ax.set_xlabel("actions decoded per latent z (policy decides every H steps)")
    ax.set_ylabel("relocate success (%)  — CPU eval")
    ax.set_ylim(-3, 103)
    ax.set_title("(a) action chunks: one z → the next H actions")
    ax.legend(loc="lower right", fontsize=8)
    ax = axs[0, 1]
    shades = {1: "#9ec5f0", 4: "#4a8fdc", 8: "#174f96"}
    for h, pat in [(1, R.format("vae", "vae8none_b0.001")), (4, R.format("chunk", "vae8none_H4")), (8, R.format("chunk", "vae8none_H8"))]:
        piv = _curve(pat)
        if piv is not None:
            ax.plot(piv.index / 1e6, piv.mean(axis=1) * 100, color=shades[h], lw=2, label=f"H={h}")
            ax.fill_between(piv.index / 1e6, piv.min(axis=1) * 100, piv.max(axis=1) * 100, color=shades[h], alpha=0.12)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel("GPU eval success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("(b) learning curves, z=8, decoder sees nothing")
    ax.legend(loc="lower right", fontsize=8)
    ax = axs[1, 0]
    arch = [("width 128", "arch", "vae8std_w128"), ("width 256\n(default)", "vae", "vae8std_b0.001"), ("width 512", "arch", "vae8std_w512"),
            ("width 1024", "arch", "vae8std_w1024"), ("2 layers", "arch", "vae8std_L2"), ("3 layers\n(default)", "vae", "vae8std_b0.001"),
            ("5 layers", "arch", "vae8std_L5")]
    for i, (lab, wk, name) in enumerate(arch):
        v = [q["cpu"] for q in runs(R.format(wk, name)).values()]
        summ.setdefault("arch", {})[lab.replace("\n", " ")] = v
        col = INK2 if "default" in lab else AQUA
        ax.bar(i + (0.4 if i >= 4 else 0), np.mean(v) * 100 if v else 0, 0.7, color=col, zorder=2)
        ax.scatter([i + (0.4 if i >= 4 else 0)] * len(v), np.array(v) * 100, s=14, color=INK, zorder=3, lw=0)
    ax.set_xticks([i + (0.4 if i >= 4 else 0) for i in range(len(arch))], [a[0] for a in arch], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("relocate success (%)  — CPU eval")
    ax.set_title("(c) VAE MLP size  (z=8, decoder sees std obs, β=1e-3; one VAE per size)")
    ax = axs[1, 1]
    lams = ["0", "0.0001", "0.001", "0.01"]
    for i, lam in enumerate(lams):
        v = [q["cpu"] for q in runs(R.format("sae", f"sae8std_b{lam}")).values()]
        summ.setdefault("sae", {})[lam] = v
        ax.bar(i, np.mean(v) * 100 if v else 0, 0.6, color=ORANGE, zorder=2)
        ax.scatter([i] * len(v), np.array(v) * 100, s=14, color=INK, zorder=3, lw=0)
        if not v:
            ax.text(i, 3, "queued", ha="center", fontsize=8, color=INK2)
    ref = [q["cpu"] for q in runs(R.format("vae", "vae8std_b0.001")).values()]
    if ref:
        ax.axhline(np.mean(ref) * 100, color=AQUA, lw=2, ls="--", zorder=1)
        ax.text(3.45, np.mean(ref) * 100 + 2, f"VAE-8 (β 1e-3): {np.mean(ref) * 100:.0f}%", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(4), ["λ=0\n(plain AE)", "λ=1e-4", "λ=1e-3", "λ=1e-2\n(78% zeros, 3 codes alive)"], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_title("(d) sparse autoencoder  (z=8, decoder sees std obs; λ = L1 weight)")
    fig.suptitle("Action chunks, VAE size and sparse AE  (relocate, std obs, σ=1, 3 seeds; dots = seeds)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("media/w3_chunk_arch_sae.png", dpi=120)


def _bars(ax, x, v, col, w):
    ax.bar(x, np.mean(v) * 100 if v else 0, w, color=col, zorder=2, edgecolor="white", lw=1)
    ax.scatter([x] * len(v), np.array(v) * 100, s=14, color=INK, zorder=3, lw=0)
    if not v:
        ax.text(x, 3, "queued", ha="center", fontsize=7, color=INK2, rotation=90, va="bottom")


def repeat_vq(summ):
    """(a) action repeat x4 vs per-step vs chunked VAE (H=4), (b) learning curves for VAE-8 sees nothing, (c) VQ-VAE."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    R = "runs_gpu/week3_{}/relocate/{}/std/s*"
    spaces = [("Full joints\n(σ 0.2)", "full", ("sigma", "full_sig0.2"), None),
              ("PCA-8\n(σ 1.6)", "pca8", ("sigma", "pca8_sig1.6"), None),
              ("VAE-8 sees std obs\n(σ 1)", "vae8std", ("vae", "vae8std_b0.001"), ("chunk", "vae8std_H4")),
              ("VAE-8 sees nothing\n(σ 1)", "vae8none", ("vae", "vae8none_b0.001"), ("chunk", "vae8none_H4"))]
    kinds = [("one action per decision", BLUE), ("same action repeated 4×", ORANGE), ("VAE chunk: 4 different actions per z", AQUA)]
    ax = axs[0]
    for i, (lab, name, per, chk) in enumerate(spaces):
        srcs = [per, ("repeat", f"{name}_R4"), chk]
        for k, src in enumerate(srcs):
            if src is None:
                continue
            v = [q["cpu"] for q in runs(R.format(*src)).values()]
            summ.setdefault("repeat", {})[f"{name}:{['step', 'repeat4', 'chunk4'][k]}"] = v
            _bars(ax, i + (k - 1) * 0.26, v, kinds[k][1], 0.25)
    for lab, col in kinds:
        ax.bar([0], [0], color=col, label=lab)
    ax.set_xticks(range(len(spaces)), [s[0] for s in spaces], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("relocate success (%)  — CPU eval")
    ax.set_title("(a) is the chunk gain just deciding less often?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=3)
    ax = axs[1]
    for lab, pat, col in [("one action per decision", R.format("vae", "vae8none_b0.001"), BLUE),
                          ("repeated 4×", R.format("repeat", "vae8none_R4"), ORANGE), ("VAE chunk H=4", R.format("chunk", "vae8none_H4"), AQUA)]:
        piv = _curve(pat)
        if piv is not None:
            ax.plot(piv.index / 1e6, piv.mean(axis=1) * 100, color=col, lw=2, label=lab)
            ax.fill_between(piv.index / 1e6, piv.min(axis=1) * 100, piv.max(axis=1) * 100, color=col, alpha=0.12)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel("GPU eval success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("(b) learning curves, VAE-8 sees nothing")
    ax.legend(loc="lower right", fontsize=8)
    ax = axs[2]
    vq = [("512 codes\nsnapped", "vq8std_K512", BLUE), ("512 codes\ncontinuous z", "vq8std_K512cont", ORANGE), ("64 codes\nsnapped", "vq8std_K64", BLUE)]
    for i, (lab, name, col) in enumerate(vq):
        v = [q["cpu"] for q in runs(R.format("vq", name)).values()]
        summ.setdefault("vq", {})[name] = v
        _bars(ax, i, v, col, 0.6)
    ref = [q["cpu"] for q in runs(R.format("vae", "vae8std_b0.001")).values()]
    if ref:
        ax.axhline(np.mean(ref) * 100, color=AQUA, lw=2, ls="--", zorder=1)
        ax.text(2.45, np.mean(ref) * 100 + 2, f"VAE-8 (Gaussian latent): {np.mean(ref) * 100:.0f}%", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(3), [v[0] for v in vq], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_title("(c) VQ-VAE  (z=8, decoder sees std obs, σ=1)")
    fig.suptitle("Action-repeat control and VQ-VAE  (relocate, std obs, 3 seeds; dots = seeds)", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig("media/w3_repeat_vq.png", dpi=120)


if __name__ == "__main__":
    summ = {}
    sigma_sweep(summ)
    sigma_curves()
    vae_variants(summ)
    chunk_arch(summ)
    repeat_vq(summ)
    json.dump(summ, open("media/w3_summary.json", "w"), indent=1)
    print("ok")
