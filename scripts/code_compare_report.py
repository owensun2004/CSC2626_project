"""Report for scripts/code_compare.py: runs_code/cmp/report.md + runs_code/cmp/curves.png (from the run dirs alone).

  python scripts/code_compare_report.py [--root runs_code/cmp]

Per task and method (mean +- std over seeds):
  - held-out success (100 episodes) of the policy the method would ship after each iteration: its best-so-far
    iteration by TRAIN success (30 episodes); after a run stops its last value is carried forward (marked *)
  - per-iteration train success (what the plateau rule sees)
  - final held-out test of the best iteration, when / why each seed stopped, LLM time, turns, tool calls
Plus the skill library: items per scope, who added them, gate results.
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_compare import LABEL, METHODS, TASKS, best_iter, read_run  # noqa: E402

C = {"grasp_rl": "#d55e00", "code_only": "#4b5563", "code_dmp": "#9ca3af"}   # presentation colors (code_grasp_figs.py)


def load(root):
    runs = collections.defaultdict(dict)   # (task, method) -> {seed: data}
    for d in sorted(glob.glob(os.path.join(root, "*_s[0-9]"))):
        task, rest = os.path.basename(d).split("_", 1)
        method, k = rest.rsplit("_s", 1)
        tr, te, summ = read_run(d)
        if not tr:
            continue
        shipped = []
        for i in range(len(tr)):
            b = best_iter(tr[: i + 1])
            shipped.append((te[b] or {}).get("success", np.nan) if te[b] is not None else np.nan)
        usage = []
        for i in range(len(tr)):
            p = os.path.join(d, f"iter_{i:02d}", "answer.json")
            usage.append(json.load(open(p)) if os.path.exists(p) else {})
        stop = open(os.path.join(d, "STOP")).read().strip() if os.path.exists(os.path.join(d, "STOP")) else ""
        runs[(task, method)][int(k)] = dict(
            train=[x["success"] for x in tr], heldout=[(x or {}).get("success", np.nan) for x in te], shipped=shipped,
            test=(summ.get("test") or {}).get("success"), done="test" in summ, stop=stop, n=len(tr), dir=d,
            latency=sum((u.get("latency_s") or 0) for u in usage),
            turns=[(u.get("usage") or {}).get("turns") for u in usage],
            tool_calls=[(u.get("usage") or {}).get("tool_calls") for u in usage])
    return runs


def stack(seeds, key, n):
    """seeds x n array; values after a run's last iteration carry forward its last value (marked separately)."""
    out, carried = [], []
    for s in seeds.values():
        v = list(s[key])
        c = [False] * len(v)
        if v and len(v) < n and s["done"]:
            c += [True] * (n - len(v))
            v += [v[-1]] * (n - len(v))
        v += [np.nan] * (n - len(v))
        c += [False] * (n - len(c))
        out.append(v[:n])
        carried.append(c[:n])
    return np.array(out, float), np.array(carried)


def ms(a):
    a = a[~np.isnan(a)]
    if not len(a):
        return "–"
    return f"{100 * a.mean():.0f}" + (f" ± {100 * a.std():.0f}" if len(a) > 1 else "") + (f" (n={len(a)})" if len(a) < 3 else "")


def report(root):
    runs = load(root)
    if not runs:
        print("no runs yet")
        return
    L = ["# RL grasp + coding vs coding only vs coding + demo DMPs", "",
         "Success rates in %, mean ± std over seeds (n shown when fewer than 3 seeds have data). "
         "**Shipped held-out** = held-out success (100 episodes, seeds 5000–5099) of the iteration the method would "
         "pick so far (best train success on its 30 training episodes). `*` = some seeds had already stopped and carry "
         "their final value forward. Runs stop when train success plateaus (see scripts/code_compare.py).", "",
         "**Caveat:** seed 0 ran with one skill library shared by all three methods on a task (agents read each other's "
         "notes and tools), so its method differences are confounded. Seeds 1–2 each have their own library per method and "
         "seed (shared across that method's 3 tasks only).", ""]
    L += ["## Final results", "", "| task | method | final held-out test | iterations (per seed) | why stopped | "
          "LLM time / run |", "|---|---|---|---|---|---|"]
    for task in TASKS:
        for m in METHODS:
            S = runs.get((task, m))
            if not S:
                continue
            tests = np.array([s["test"] if s["test"] is not None else np.nan for s in S.values()], float)
            why = "; ".join(f"s{k}: " + ("saturated" if s["stop"].startswith("saturated") else "cap" if s["stop"].startswith("cap") else "plateau" if s["stop"]
                                         else "cap" if s["done"] else "running") for k, s in sorted(S.items()))
            L.append(f"| {task} | {LABEL[m]} | {ms(tests)} | {', '.join(str(s['n']) for _, s in sorted(S.items()))} | "
                     f"{why} | {np.mean([s['latency'] for s in S.values()]) / 60:.0f} min |")
    for key, title in (("shipped", "Shipped held-out success per iteration"),
                       ("train", "Train success per iteration (30 episodes; what the plateau rule sees)")):
        L += ["", f"## {title}", ""]
        for task in TASKS:
            ms_ = [m for m in METHODS if (task, m) in runs]
            if not ms_:
                continue
            n = max(s["n"] for m in ms_ for s in runs[(task, m)].values())
            L += [f"**{task}**", "", "| method | " + " | ".join(str(i + 1) for i in range(n)) + " |",
                  "|---|" + "---|" * n]
            for m in ms_:
                a, c = stack(runs[(task, m)], key, n)
                L.append(f"| {LABEL[m]} | " + " | ".join(ms(a[:, i]) + ("*" if c[:, i].any() else "") for i in range(n)) + " |")
            L.append("")
    # agent tool use
    L += ["## Agent tool use (mean per LLM call)", "", "| task | method | turns | tool calls |", "|---|---|---|---|"]
    for task in TASKS:
        for m in METHODS:
            S = runs.get((task, m))
            if S:
                t = [x for s in S.values() for x in s["turns"] if x is not None]
                tc = [x for s in S.values() for x in s["tool_calls"] if x is not None]
                L.append(f"| {task} | {LABEL[m]} | {np.mean(t) if t else float('nan'):.1f} | "
                         f"{np.mean(tc) if tc else float('nan'):.1f} |")
    # library
    mans = sorted(glob.glob(os.path.join(root, "skill_lib", "manifest.jsonl"))
                  + glob.glob(os.path.join(root, "skill_libs", "*", "manifest.jsonl")))
    for man in mans:
        name = os.path.basename(os.path.dirname(man))
        recs = [json.loads(x) for x in open(man) if x.strip()]
        L += ["", f"## Skill library `{name}`" + (" (seed 0: one library shared by ALL methods)" if name == "skill_lib"
                                                   else f" (method {name.rsplit('_s', 1)[0]}, seed {name.rsplit('_s', 1)[1]} only)")]
        L += ["", f"{len(recs)} submissions; "
              f"{sum(r['status'] == 'merged' for r in recs)} merged ({sum(bool(r.get('demoted')) for r in recs)} "
              f"demoted from shared to task), {sum(r['status'] == 'rejected' for r in recs)} rejected.", "",
              "| scope | kind | name | added by | summary |", "|---|---|---|---|---|"]
        for r in recs:
            if r["status"] == "merged":
                a = r["author"]
                scope = "shared" if r["scope"] == "shared" else f"task ({a['task']})"
                L.append(f"| {scope} | {r['kind'][:-1]} | {os.path.basename(r.get('file', r['name']))} | "
                         f"{a['task']} / {a['method']} s{a.get('seed')} it{a.get('iter')} | {r['summary'][:100]} |")
    open(os.path.join(root, "report.md"), "w").write("\n".join(L) + "\n")
    figure(runs, os.path.join(root, "curves.png"))
    print(f"wrote {os.path.join(root, 'report.md')} and curves.png")


def figure(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False})
    tasks = [t for t in TASKS if any((t, m) in runs for m in METHODS)]
    fig, axs = plt.subplots(2, len(tasks), figsize=(3.8 * len(tasks), 5.6), sharey=True, squeeze=False)
    style = {"grasp_rl": dict(ls="-", marker="o", lw=2.4, ms=4), "code_only": dict(ls="-", marker="o", lw=1.8, ms=3.5),
             "code_dmp": dict(ls="--", marker="D", lw=1.4, ms=4.5, mfc="none")}
    for j, task in enumerate(tasks):
        for row, key, ylab in ((0, "shipped", "held-out success of\nshipped policy (%)"),
                               (1, "train", "train success\nper iteration (%)")):
            ax = axs[row, j]
            for m in METHODS:
                S = runs.get((task, m))
                if not S:
                    continue
                n = max(s["n"] for s in S.values())
                a, _ = stack(S, key, n)
                x = np.arange(1, n + 1)
                for r in a:   # seeds: thin
                    ax.plot(x, 100 * r, color=C[m], lw=0.7, alpha=0.35, ls=style[m]["ls"])
                with np.errstate(all="ignore"):
                    mean = np.nanmean(a, 0)
                ax.plot(x, 100 * mean, color=C[m], label=LABEL[m], clip_on=False, **style[m])
            ax.set_ylim(0, 100)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(axis="y", color="0.92", lw=0.6)
            if row == 0:
                ax.set_title(task.capitalize())
            if row == 1:
                ax.set_xlabel("LLM iteration")
            if j == 0:
                ax.set_ylabel(ylab)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.01, "bold = mean over seeds, thin = individual seeds; stopped runs carry their final value "
             "forward", ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_code/cmp")
    report(ap.parse_args().root)


if __name__ == "__main__":
    main()
