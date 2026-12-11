"""Validate artifacts and summarize the bounded Fir GPU smoke test."""
import argparse
import csv
import json
import math
from pathlib import Path


def summarize(root):
    results = {}
    for name in ("door_full", "hammer_ppo_bc"):
        out = root / name
        with (out / "train.csv").open() as f:
            rows = list(csv.DictReader(f))
        last = rows[-1]
        assert int(last["step"]) == 1_048_576, (name, last)
        for field in ("pg_loss", "v_loss", "approx_kl", "std", "eval_return", "eval_success"):
            assert math.isfinite(float(last[field])), (name, field, last[field])
        for checkpoint in ("best.pkl", "last.pkl"):
            assert (out / checkpoint).stat().st_size > 0
        results[name] = {field: float(last[field]) for field in ("step", "sps", "std", "eval_return", "eval_success")}
    bc = root / "hammer_bc"
    assert (bc / "bc.pkl").stat().st_size > 0
    metrics = json.loads((bc / "bc_metrics.json").read_text())
    initial = json.loads((bc / "initial_eval.json").read_text())
    results["hammer_bc"] = dict(metrics=metrics, evaluation=initial)
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    (root / "DONE").write_text("GPU setup, PPO, latent BC, and PPO-from-BC passed.\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
