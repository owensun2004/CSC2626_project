"""analyze: general rollout analysis for any task (summary, failures, phases, one episode, compare iterations, errors, plots).
Usage: python lib/shared/tools/analyze.py <command> [args]   (run `... analyze.py -h` / `<command> -h` for details)
  summary                       success / end reasons / last phase of failures, per iteration
  failures ITER                 failed episodes grouped by (end reason, last phase), with their key statistics
  correlate ITER                per-episode statistics: mean over successes vs failures (what separates them)
  cols ITER                     the per-step columns recorded in the rollouts
  episode ITER SEED [--cols a,b] [--stride 10] [--t0 0] [--t1 400]   per-step table of one episode
  phases ITER                   per phase: how many episodes reach it, entry step, duration, failures that end in it
  compare ITER_A ITER_B [--col c]   seeds that flipped between two iterations and where their trajectories diverge
  errors ITER                   exceptions grouped by traceback
  plot ITER SEED --cols a,b [--seeds s1,s2]   PNG of columns over time -> scratch/plot_*.png (open it with Read)
ITER may be negative (-1 = latest iteration).
Example: python lib/shared/tools/analyze.py summary
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

ROOT = "rollouts"


def iters():
    return sorted(int(os.path.basename(d).split("_")[1]) for d in glob.glob(os.path.join(ROOT, "iter_*"))
                  if os.path.exists(os.path.join(d, "episodes.jsonl")))


def it_dir(i):
    all_ = iters()
    if not all_:
        sys.exit("no rollouts yet")
    i = all_[i] if i < 0 else i
    d = os.path.join(ROOT, f"iter_{i:02d}")
    if not os.path.isdir(d):
        sys.exit(f"no rollouts for iteration {i}; available: {all_}")
    return d


def episodes(i):
    with open(os.path.join(it_dir(i), "episodes.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def trace(i, seed):
    p = os.path.join(it_dir(i), f"seed_{seed}.npz")
    if not os.path.exists(p):
        sys.exit(f"no trace for seed {seed} in iteration {i} (the episode may have failed to start)")
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def last_phase(tr):
    ph = tr.get("phase")
    return str(ph[-1]) if ph is not None and len(ph) else ""


def fmtv(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


SKIP = {"seed", "success", "any_success", "end", "error", "steps", "target"}


def cmd_summary(a):
    print("iter | n | success | any success | mean return | mean steps | end reasons | last phase of failures")
    for i in iters():
        E = episodes(i)
        ends = collections.Counter(e["end"] for e in E)
        lp = collections.Counter(e.get("last_phase", "") or "-" for e in E if not e["success"])
        print(f"{i} | {len(E)} | {np.mean([e['success'] for e in E]):.2f} | {np.mean([e['any_success'] for e in E]):.2f} | "
              f"{np.mean([e['ret'] for e in E]):.1f} | {np.mean([e['steps'] for e in E]):.0f} | "
              f"{dict(ends.most_common(4))} | {dict(lp.most_common(5))}")


def cmd_failures(a):
    E = episodes(a.iter)
    groups = collections.defaultdict(list)
    for e in E:
        if not e["success"]:
            groups[(e["end"], e.get("last_phase", "") or "-")].append(e)
    if not groups:
        print("no failures")
        return
    keys = [k for k, v in E[0].items() if k not in SKIP and isinstance(v, (int, float)) and not isinstance(v, bool)]
    for (end, ph), G in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"\n## {len(G)} failures: end='{end}', last phase='{ph}'  seeds {[g['seed'] for g in G]}")
        for k in keys:
            vals = [g[k] for g in G if g.get(k) is not None]
            if vals:
                print(f"  {k}: mean {np.mean(vals):.3f}  min {np.min(vals):.3f}  max {np.max(vals):.3f}")


def cmd_correlate(a):
    E = episodes(a.iter)
    S, F = [e for e in E if e["success"]], [e for e in E if not e["success"]]
    print(f"{len(S)} successes, {len(F)} failures")
    print("statistic | mean (success) | mean (failure) | failures with value missing (None = event never happened)")
    for k, v in E[0].items():
        if k in SKIP or isinstance(v, (str, list, dict)) or isinstance(v, bool):
            continue
        s = [e[k] for e in S if e.get(k) is not None]
        f = [e[k] for e in F if e.get(k) is not None]
        print(f"{k} | {np.mean(s) if s else float('nan'):.3f} | {np.mean(f) if f else float('nan'):.3f} | "
              f"{sum(e.get(k) is None for e in F)}")


def cmd_cols(a):
    E = episodes(a.iter)
    tr = trace(a.iter, E[0]["seed"])
    print(f"{len(tr)} columns, {len(tr['t'])} steps (seed {E[0]['seed']}):")
    print(", ".join(tr.keys()))


DEFAULT_COLS = ("phase", "reward", "at_goal", "grasp_active", "contacts")


def cmd_episode(a):
    tr = trace(a.iter, a.seed)
    if a.cols:
        cols = [c for c in a.cols.split(",") if c]
    else:
        cols = [c for c in DEFAULT_COLS if c in tr] + [c for c in tr if c.startswith("d_")]
        cols += [c for c in ("latch", "hinge", "nail_depth", "fingers") if c in tr]
    bad = [c for c in cols if c not in tr]
    if bad:
        sys.exit(f"unknown columns {bad}; see `analyze.py cols {a.iter}`")
    t = tr["t"]
    sel = (t >= a.t0) & (t <= a.t1) & ((t - a.t0) % a.stride == 0)
    if a.events:  # also every phase change
        ph = tr.get("phase")
        if ph is not None:
            sel |= np.r_[True, ph[1:] != ph[:-1]]
    print("t | " + " | ".join(cols))
    for j in np.where(sel)[0]:
        print(f"{int(t[j])} | " + " | ".join(fmtv(tr[c][j].item() if hasattr(tr[c][j], 'item') else tr[c][j]) for c in cols))
    E = {e["seed"]: e for e in episodes(a.iter)}.get(a.seed, {})
    print(f"end: {E.get('end')}, success {E.get('success')}, steps {E.get('steps')}")


def cmd_phases(a):
    E = episodes(a.iter)
    info = collections.defaultdict(lambda: dict(n=0, entry=[], dur=[], fail_end=0, succ=0))
    order = []
    for e in E:
        p = os.path.join(it_dir(a.iter), f"seed_{e['seed']}.npz")
        if not os.path.exists(p):
            continue
        ph = np.load(p)["phase"]
        if not len(ph):
            continue
        change = np.r_[0, np.where(ph[1:] != ph[:-1])[0] + 1, len(ph)]
        seen = set()
        for s0, s1 in zip(change[:-1], change[1:]):
            name = str(ph[s0]) or "-"
            if name not in order:
                order.append(name)
            d = info[name]
            if name not in seen:
                d["n"] += 1
                d["entry"].append(int(s0))
                d["succ"] += int(e["success"])
                seen.add(name)
            d["dur"].append(int(s1 - s0))
        if not e["success"]:
            info[str(ph[-1]) or "-"]["fail_end"] += 1
    if not order:
        print("no phases recorded: set mem['phase'] in your policy")
        return
    print("phase | episodes reaching it | success rate of those | mean entry step | mean duration per visit | "
          "failures ending in it")
    for name in order:
        d = info[name]
        print(f"{name} | {d['n']} | {d['succ'] / max(d['n'], 1):.2f} | {np.mean(d['entry']):.0f} | "
              f"{np.mean(d['dur']):.0f} | {d['fail_end']}")


def cmd_compare(a):
    A = {e["seed"]: e for e in episodes(a.a)}
    B = {e["seed"]: e for e in episodes(a.b)}
    common = sorted(set(A) & set(B))
    print(f"iteration {a.a}: success {np.mean([A[s]['success'] for s in common]):.2f}; "
          f"iteration {a.b}: {np.mean([B[s]['success'] for s in common]):.2f} on {len(common)} common seeds")
    for label, flip in (("lost (success -> failure)", [s for s in common if A[s]["success"] and not B[s]["success"]]),
                        ("gained (failure -> success)", [s for s in common if not A[s]["success"] and B[s]["success"]])):
        print(f"\n{label}: {flip}")
        for s in flip[: a.max]:
            ta, tb = trace(a.a, s), trace(a.b, s)
            n = min(len(ta["t"]), len(tb["t"]))
            if not a.col:
                a.col = next((c for c in ta if c.startswith("d_")), "t")
            msg = f"  seed {s}: end {A[s]['end']!r} -> {B[s]['end']!r}; last phase {last_phase(ta)!r} -> {last_phase(tb)!r}"
            if a.col in ta and a.col in tb and n:
                d = np.abs(ta[a.col][:n].astype(float) - tb[a.col][:n].astype(float))
                j = int(np.argmax(d > a.tol)) if (d > a.tol).any() else None
                msg += (f"; {a.col} first differs by > {a.tol} at t={j}" if j is not None
                        else f"; {a.col} within {a.tol} for the {n} common steps")
            print(msg)


def cmd_errors(a):
    E = episodes(a.iter)
    errs = collections.defaultdict(list)
    for e in E:
        if e.get("error"):
            errs[e["error"]].append(e["seed"])
    if not errs:
        print("no errors")
    for tb, seeds in errs.items():
        print(f"## seeds {seeds}\n{tb.strip()[-3000:]}\n")


def cmd_plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in a.cols.split(",") if c]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else [a.seed]
    fig, axs = plt.subplots(len(cols), 1, figsize=(8, 2.0 * len(cols)), sharex=True, squeeze=False)
    for s in seeds:
        tr = trace(a.iter, s)
        for ax, c in zip(axs[:, 0], cols):
            if c not in tr:
                sys.exit(f"unknown column {c}")
            ax.plot(tr["t"], tr[c].astype(float), label=f"seed {s}")
            ax.set_ylabel(c, fontsize=8)
        if "phase" in tr:  # phase changes as vertical lines (first seed only)
            ph = tr["phase"]
            if s == seeds[0]:
                for j in np.where(ph[1:] != ph[:-1])[0] + 1:
                    for ax in axs[:, 0]:
                        ax.axvline(tr["t"][j], color="0.7", lw=0.6)
                    axs[0, 0].text(tr["t"][j], axs[0, 0].get_ylim()[1], str(ph[j])[:10], fontsize=6, rotation=60)
    axs[0, 0].legend(fontsize=7)
    axs[-1, 0].set_xlabel("t")
    os.makedirs("scratch", exist_ok=True)
    out = a.out or os.path.join("scratch", f"plot_it{a.iter}_s{'-'.join(map(str, seeds))}_{'-'.join(cols)[:40]}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("summary")
    for name in ("failures", "correlate", "cols", "phases", "errors"):
        sp.add_parser(name).add_argument("iter", type=int)
    p = sp.add_parser("episode")
    p.add_argument("iter", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("--cols", default="")
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--t0", type=int, default=0)
    p.add_argument("--t1", type=int, default=10 ** 6)
    p.add_argument("--events", action="store_true", help="also print every step where the phase changes")
    p = sp.add_parser("compare")
    p.add_argument("a", type=int)
    p.add_argument("b", type=int)
    p.add_argument("--col", default="", help="column to locate the divergence (default: the first d_* distance column)")
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--max", type=int, default=8)
    p = sp.add_parser("plot")
    p.add_argument("iter", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("--cols", required=True)
    p.add_argument("--seeds", default="")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    {"summary": cmd_summary, "failures": cmd_failures, "correlate": cmd_correlate, "cols": cmd_cols,
     "episode": cmd_episode, "phases": cmd_phases, "compare": cmd_compare, "errors": cmd_errors,
     "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
