"""Summarize BC-only and PPO results without combining distinct study stages."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs_gpu/extension_v1"))
    p.add_argument("--out", type=Path, default=Path("runs_gpu/extension_v1/summary"))
    args = p.parse_args()
    rows = []
    for stage in ["bc", "ppo", "ppo_bc", "sigma"]:
        for path in sorted((args.runs / stage).rglob("args.json")):
            a = json.loads(path.read_text())
            result = dict(stage=stage, task=a["task"], rep=path.parts[-4], obs=a["obs_mode"], seed=a["seed"],
                          init_sigma=np.exp(a["init_logstd"]), complete=(path.parent / "DONE").exists())
            initial_path = path.with_name("initial_eval.json")
            initial = json.loads(initial_path.read_text()) if initial_path.exists() else {}
            result["initial_success"] = initial.get("eval_success", np.nan)
            if stage == "bc":
                if not initial:
                    continue
                result.update(steps=0, final_success=initial["eval_success"], late_success=initial["eval_success"])
            else:
                csv = path.with_name("train.csv")
                if not csv.exists() or csv.stat().st_size == 0:
                    continue
                d = pd.read_csv(csv)
                if "eval_success" not in d:
                    continue
                d = d[d.eval_success.notna()].sort_values("step")
                if d.empty:
                    continue
                last = d.iloc[-1]
                x, y = d.step.to_numpy(), d.eval_success.to_numpy()
                if initial:
                    x, y = np.r_[0, x], np.r_[initial["eval_success"], y]
                reached = x[y >= .9]
                result.update(steps=int(last.step), final_success=float(last.eval_success),
                              late_success=float(d.eval_success.tail(3).mean()),
                              success_auc=float(np.trapezoid(y, x) / (x[-1] - x[0])) if x[-1] > x[0] else np.nan,
                              first_eval_90_steps=int(reached[0]) if len(reached) else np.nan,
                              approximate_ppo_seconds=float(last.step / last.sps))
            rows.append(result)
    args.out.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No completed evaluations yet. Run the BC/PPO stages first.")
        return
    d = pd.DataFrame(rows)
    d.to_csv(args.out / "per_seed.csv", index=False)
    summary = d.groupby(["stage", "task", "rep", "obs", "init_sigma"]).agg(
        seeds=("seed", "count"), complete=("complete", "sum"),
        mean_late_success=("late_success", "mean"), sd_late_success=("late_success", "std"),
        mean_final_success=("final_success", "mean"))
    summary.to_csv(args.out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
