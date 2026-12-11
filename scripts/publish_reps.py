"""Prepare and upload only Door/Hammer representation artifacts to Hugging Face.

Prepare with the project Python; upload with the isolated Hugging Face client.
The upload is pinned to the reviewed base commit and preserves Owen's files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REPO = "theOman/CSC2626_Project"
PREFIX = "Door_Hammer_checkpoints"
DEFAULT_STAGE = ROOT / ".tools/hf-upload-door-hammer"
CHECKPOINTS = ["pca_k8.pt", "dct_k8.pt", "vae_none_z8_b0.001.pt", "vae_hand_z8_b0.001.pt",
               "vae_std_z8_b0.001.pt", "vae_priv_z8_b0.001.pt"]
DOCUMENTATION = """

## Door/Hammer encoder and decoder extension

`Door_Hammer_checkpoints/` adds the representation checkpoints used for the Door
and Hammer extension. Paths below this folder match the code repository, just
as they do below `Owen_checkpoints/`.

| path under `Door_Hammer_checkpoints/` | contents |
|---|---|
| `reps/<task>/extension_v1/pca_k8.pt` | PCA encoder/decoder basis, action mean and latent whitening scales |
| `reps/<task>/extension_v1/dct_k8.pt` | DCT encoder/decoder basis, action mean and latent whitening scales |
| `reps/<task>/extension_v1/vae_<cond>_z8_b0.001.pt` | both VAE encoder and decoder weights, conditioning statistics, architecture, and evaluation metadata |
| `reps/<task>/extension_v1/args.json` | representation-training settings |
| `reps/<task>/extension_v1/metrics_none-hand-std-priv.json` | held-out reconstruction and prior-coverage metrics |
| `manifest.json` | artifact SHA256 hashes, input dimensions, training/data provenance, and validation results |

There are **12 representation checkpoint files**, six per task. Every latent
space has dimension **8**. Door has 28 actuator outputs; Hammer has 26. VAE
conditioning variants are `none`, `hand`, `std`, and `priv`:

| task | none | hand | std | priv |
|---|---:|---:|---:|---:|
| Door conditioning dimension | 0 | 28 | 39 | 120 |
| Hammer conditioning dimension | 0 | 26 | 46 | 134 |

The VAEs use a 256-wide, three-hidden-layer encoder and decoder, beta 0.001,
20,000 updates, and training seed 0. Each representation uses 20 training and
5 held-out D4RL human demonstration episodes, split seed 0; held-out episode IDs
are `[0, 3, 12, 15, 21]`. This differs from Owen's original 25-demo BC pilot.
The VAE encoder consumes the action and conditioning state; the decoder consumes
the latent and conditioning state. Conditioning normalization is stored inside
the VAE checkpoint. These are frozen representation models, not PPO policies.

Download inside the code repository:

```bash
hf download theOman/CSC2626_Project --include "Door_Hammer_checkpoints/*" --local-dir hf_ckpt
cp -r hf_ckpt/Door_Hammer_checkpoints/reps .
```

Load the original checkpoint format with `latact.action_reps.load_rep`:

```python
import torch
from latact.action_reps import load_rep

rep = load_rep("reps/door/extension_v1/vae_std_z8_b0.001.pt")
z = torch.zeros(1, rep.dim)  # (1, 8)
# c is the standard Door state vector from the project's feature extractor.
c = torch.as_tensor(door_std_state, dtype=torch.float32).reshape(1, 39)
with torch.no_grad():
    action = rep.decode(z, c).clamp(-1, 1)  # (1, 28)
    latent_mean = rep.encode(action, c)    # (1, 8)
```

Use the feature variant and ordering named by `rep.cond_mode`; the matching
feature code hashes and processed-demo hashes are recorded in the manifest.
PCA/DCT models use `cond_mode="none"` and implement both linear transforms.
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_public(path):
    with urllib.request.urlopen(f"https://huggingface.co/{path}", timeout=30) as response:
        return response.read()


def prepare(stage):
    import numpy as np
    import torch
    from latact.action_reps import load_rep

    torch.set_num_threads(1)
    info = json.loads(get_public(f"api/models/{REPO}"))
    readme = get_public(f"{REPO}/raw/{info['sha']}/README.md").decode()
    readme = readme.replace("(Adroit relocate + pen)", "(Adroit relocate + pen + door + hammer)")
    readme = readme.replace(
        "Everything is under `Owen_checkpoints/` (Owen's part: relocate + pen); below that, paths match the code repo.",
        "`Owen_checkpoints/` contains Owen's Relocate/Pen policies, representations, and processed demos.\n"
        "`Door_Hammer_checkpoints/` adds Door/Hammer encoder and decoder checkpoints (see below).\n"
        "Within each folder, paths match the code repository. The original Owen files are described here:")
    if "## Door/Hammer encoder and decoder extension" not in readme:
        readme = readme.rstrip() + DOCUMENTATION + "\n"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "README.md").write_text(readme)
    entries, checks, data_hashes = {}, [], {}
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in
                     [ROOT / "latact" / name for name in ("action_reps.py", "train_reps.py", "envs.py", "demos.py")]}
    for task, action_dim in [("door", 28), ("hammer", 26)]:
        source = ROOT / "reps" / task / "extension_v1"
        assert (source / "DONE").is_file()
        args = json.loads((source / "args.json").read_text())
        assert args["dims"] == "8" and args["conds"] == "none,hand,std,priv"
        assert args["steps"] == 20000 and args["split_seed"] == args["seed"] == 0 and args["val_episodes"] == 5
        demos = ROOT / "data" / f"{task}_human.npz"
        data_hashes[str(demos.relative_to(ROOT))] = sha(demos)
        with np.load(demos) as data:
            indices = np.flatnonzero(np.isin(data["episode"], [0, 3, 12, 15, 21]))[:16]
            action = torch.as_tensor(data["actions"][indices])
            for name in CHECKPOINTS:
                rep = load_rep(str(source / name))
                assert rep.dim == 8 and rep.act_dim == action_dim
                assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
                cond = torch.as_tensor(data[f"feat_{rep.cond_mode}"][indices])
                with torch.no_grad():
                    latent = rep.encode(action, cond)
                    decoded = rep.decode(latent, cond)
                assert latent.shape == (len(indices), 8) and decoded.shape == action.shape
                assert torch.isfinite(latent).all() and torch.isfinite(decoded).all()
                checks.append(dict(task=task, file=name, kind=rep.kind, latent_dim=rep.dim,
                                   action_dim=action_dim, cond_mode=rep.cond_mode, cond_dim=cond.shape[1],
                                   finite_parameters=True, encode_decode_verified=True))
        for name in [*CHECKPOINTS, "args.json", "metrics_none-hand-std-priv.json"]:
            rel = Path(PREFIX) / "reps" / task / "extension_v1" / name
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, dest)
            entries[rel.as_posix()] = dict(sha256=sha(dest), bytes=dest.stat().st_size)
    manifest = dict(format_version=1, repo_id=REPO, prefix=PREFIX, checkpoint_count=12,
                    files=entries, checkpoints=checks, source_hashes=source_hashes,
                    processed_demo_hashes=data_hashes, train_episodes=20, held_out_episodes=[0, 3, 12, 15, 21],
                    split_seed=0, representation_seed=0)
    manifest_path = stage / PREFIX / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    paths = [*entries, f"{PREFIX}/manifest.json", "README.md"]
    assert {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()} == set(paths)
    plan = dict(repo_id=REPO, base_commit=info["sha"], status="prepared", stage=str(stage),
                paths={name: sha(stage / name) for name in paths},
                bytes=sum((stage / name).stat().st_size for name in paths), checkpoint_count=12)
    (stage.parent / "hf-door-hammer-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "paths"}, indent=2))


def upload(stage, create_pr=False):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    api = HfApi()
    who = api.whoami()
    print("Authenticated Hugging Face account:", who["name"], flush=True)
    plan = json.loads((stage.parent / "hf-door-hammer-plan.json").read_text())
    for name, digest in plan["paths"].items():
        assert sha(stage / name) == digest, f"Staging changed: {name}"
    current = api.model_info(REPO)
    remote_names = {x.rfilename for x in current.siblings}
    receipt_path = stage.parent / "hf-door-hammer-receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    pr_url = receipt.get("pr_url")
    if receipt:
        assert receipt["plan_paths"] == plan["paths"], "Saved upload receipt belongs to a different plan"
        current = api.model_info(REPO, revision=receipt["commit"])
    expected_prefix = {x for x in plan["paths"] if x.startswith(PREFIX + "/")}
    existing = {x.rfilename for x in current.siblings if x.rfilename.startswith(PREFIX + "/")}
    if existing:
        assert existing == expected_prefix, "Destination folder already has a different file set"
        for name in existing:
            local = hf_hub_download(REPO, name, revision=current.sha, cache_dir=stage.parent / "hf-verify")
            assert sha(Path(local)) == plan["paths"][name], f"Existing destination differs: {name}"
        commit = current.sha
        print("Identical checkpoint folder already exists; verified without another upload.", flush=True)
    else:
        assert current.sha == plan["base_commit"], "Repository changed; prepare again before uploading"
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=stage / name)
                      for name in plan["paths"]]
        result = api.create_commit(REPO, repo_type="model", operations=operations,
                                   commit_message="Add Door and Hammer encoder/decoder checkpoints",
                                   commit_description="12 eight-dimensional PCA/DCT/VAE representation checkpoints, training settings, held-out metrics, and SHA256 provenance. Preserve Owen's existing artifacts.",
                                   parent_commit=plan["base_commit"], create_pr=create_pr)
        commit = result.oid
        pr_url = result.pr_url
        receipt_path.write_text(json.dumps(dict(commit=commit, pr_url=pr_url, plan_paths=plan["paths"]), indent=2) + "\n")
        print("Uploaded commit:", commit, flush=True)
    after = api.model_info(REPO, revision=commit)
    assert remote_names.issubset({x.rfilename for x in after.siblings}), "Existing files disappeared"
    for name, digest in plan["paths"].items():
        if existing and name == "README.md":
            continue
        local = hf_hub_download(REPO, name, revision=commit, cache_dir=stage.parent / "hf-verify")
        assert sha(Path(local)) == digest, f"Remote SHA256 mismatch: {name}"
    report = dict(repo_id=REPO, status="uploaded_and_verified_pending_merge" if pr_url else "uploaded_and_verified",
                  commit=commit, prefix=PREFIX, pr_url=pr_url,
                  checkpoint_count=12, upload_files=len(plan["paths"]), existing_files_preserved=True,
                  url=f"https://huggingface.co/{REPO}/tree/{commit}/{PREFIX}")
    log = ROOT / "logs/huggingface-door-hammer.json"
    log.parent.mkdir(exist_ok=True)
    log.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "upload"])
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--create-pr", action="store_true", help="Upload as a pull request when direct writes are unavailable")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.stage)
    else:
        upload(args.stage, create_pr=args.create_pr)
