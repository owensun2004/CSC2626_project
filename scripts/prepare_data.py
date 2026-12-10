"""Download the original D4RL v1 demos and convert both Adroit tasks.

Run from the repository root: python scripts/prepare_data.py
Existing raw files and converted datasets are reused unless --force is set.
"""
import argparse
from pathlib import Path
import urllib.request

import h5py

from latact.demos import convert


BASE_URL = "https://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1"
ROOT = Path(__file__).resolve().parents[1]


def validate_raw(path, task):
    with h5py.File(path, "r") as f:
        keys = ["observations", "actions", "timeouts", "terminals", "infos/qpos", "infos/qvel"]
        if task == "pen":
            keys.append("infos/desired_orien")
        elif task == "door":
            keys.append("infos/door_body_pos")
        elif task == "hammer":
            keys.append("infos/board_pos")
        for key in keys:
            if key not in f:
                raise ValueError(f"{path}: missing {key}")
        n = len(f["actions"])
        if not n or any(len(f[key]) != n for key in keys):
            raise ValueError(f"{path}: empty or inconsistent arrays")


def prepare(task, root, force=False):
    raw = root / "raw_d4rl" / f"{task}-human-v1.hdf5"
    out = root / "data" / f"{task}_human.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if force or not raw.exists():
        partial = raw.with_suffix(".hdf5.part")
        try:
            url = f"{BASE_URL}/{raw.name}"
            print(f"Downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
            validate_raw(partial, task)
            partial.replace(raw)
        finally:
            partial.unlink(missing_ok=True)
    validate_raw(raw, task)
    if force or not out.exists():
        partial = out.with_name(out.stem + ".part.npz")
        try:
            convert(task, str(raw), str(partial))
            partial.replace(out)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Ready: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=["relocate", "pen", "door", "hammer"], default=["relocate", "pen", "door", "hammer"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    for task in args.tasks:
        prepare(task, args.root, args.force)


if __name__ == "__main__":
    main()
