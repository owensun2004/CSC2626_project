# Cross-task action-prior transfer: reproducibility

This release contains the completed transfer studies behind the report and
results website. Code, configurations, per-seed results and figure sources are
in GitHub. Model weights and processed datasets are under
`Transfer_checkpoints/` in [the shared Hugging Face repository](https://huggingface.co/theOman/CSC2626_Project).
Paths below that folder reproduce the code repository's directory structure.

## Completed studies

| Study | What it contains |
|---|---|
| `transfer_pen_v1` | Original Pen target: one-, two- and three-source combinations |
| `pen_vae_selection_v1` | Corrected H=1 Pen demo-budget study, actual best-validation VAE weights |
| `pen_chunk_transfer_v1` | Pen H=4/H=8 transfer and target-demo efficiency |
| `transfer_h1_all_v1` | H=1 extension to the other tasks; historical results retained |
| `transfer_h4_all_v1` | H=4 four-task study, shared 24-action VAE plus direct arm controls |
| `transfer_h4_native_v1` | Hammer/Door H=4 ablation decoding all target actuators jointly |
| `hammer_source_only_h4_bestval_v2` | Corrected single-source Hammer transfer; nine completed zero-success runs |

`media/motion_distance_all_v2/` contains the VAE-free directed action-coverage
matrix. `report/plots/transfer_h4/` and `report/plots/transfer_ablations/` contain
CSV-driven TikZ/PGFPlots figures and a concise appendix section.

The main H=4 figure combines Pen and Relocate from the shared-action study with
full-native Door and Hammer. Orange N=20 scratch points for Pen/Door/Hammer
use Owen's reference cohorts. Every plotted row records its study in
`report/plots/transfer_h4/source_summary.csv` and `source_per_seed.csv`.

## Important protocol details

- Human datasets contain 25 trajectories per task: 20 available for training
  and five for validation. Positive demo budgets are 2/4/8/16/20 training
  trajectories, with the five additional validation trajectories used for VAE
  selection. Zero-demo transfer uses neither target fitting nor target selection.
- VAEs use the **actual lowest validation-ELBO checkpoint**, frozen for PPO.
  There is no refit after checkpoint selection. Superseded Hammer all-demo
  refits and the earlier incorrect fixed-final target fits are excluded.
- In our historical demo-budget sweeps, seeds 0/1/2 vary **both VAE fitting and
  PPO**. Owen's N=20 references instead hold one seed-0 VAE fixed across three
  PPO seeds. These are distinct protocols; later fixed-VAE reruns are not part
  of this release. Single-source Hammer already uses a fixed source VAE.
- The VAE is unconditional, latent dimension eight. PPO receives standard state
  observations. There is no BC in the VAE transfer comparisons. Latent sigma
  starts at 1; direct-arm sigma starts at 0.2 where those controls exist.
- H=4 executes four commands per policy decision. Runs request 50M physical
  interactions and finish at 49,938,432. Final SR is the mean of each run's last
  three GPU evaluations, aggregated with sample SD across three seeds. Owen's
  reference evaluation cadence is 5M; ours is 1M. His Door/Hammer randomized
  fixture implementation also differs from the transfer simulator.
- The action-distance matrix uses all 25 demonstrations on both sides, 3,000
  balanced source reference chunks, and ten subsampling seeds. Its diagonal
  is zero by convention. It is a coverage diagnostic, not validated task similarity.

## Install and restore

```bash
git clone --branch Owen https://github.com/owensun2004/CSC2626_project.git
cd CSC2626_project
git checkout 225c9f5e67f8df55a6b8c207875296bf5dfa957f
uv sync --locked --extra gpu
source .venv/bin/activate

# Install the HF CLI separately if needed, then download the transfer release.
hf download theOman/CSC2626_Project --revision 6c30f906ca2136abdaf7db25f6f728d8e791343b \
  --include 'Transfer_checkpoints/*' --local-dir hf_transfer
python - <<'PYRESTORE'
from pathlib import Path
import shutil
source = Path('hf_transfer/Transfer_checkpoints')
for name in ['data', 'reps', 'runs_gpu', 'experiments', 'source_snapshots']:
    shutil.copytree(source/name, Path(name), dirs_exist_ok=True)
shutil.copy2(source/'manifest.json', 'manifest.json')
PYRESTORE
```

The release manifest gives the exact code commit, all policy paths, SHA256
hashes, source versions and reused Owen references. Use the immutable HF
revision linked in the GitHub README, including while the upload PR awaits
the owner's merge. `source_snapshots/` preserves original code/configuration
archives from the completed jobs, including the validated simulation version.

## Load and evaluate

```python
import torch
from latact.action_reps import load_rep

rep = load_rep('runs_gpu/transfer_h4_native_v1/demo_efficiency/'
               'hammer/vae_pretrained_n0/std/s0/representation.pt')
with torch.no_grad():
    actions = rep.decode(torch.zeros(1, rep.dim), torch.empty(1, 0))
assert actions.shape == (1, 4 * 26)
```

```bash
# CPU evaluation in the matching simulator, using the restored frozen decoder.
MUJOCO_GL=egl python -m latact.viz evalcpu \
  --ckpt runs_gpu/transfer_h4_native_v1/demo_efficiency/hammer/vae_pretrained_n0/std/s0/last.pkl \
  --out /tmp/hammer-transfer-eval.json
```

Our runs provide both `best.pkl` and `last.pkl`. Some older Owen reference runs
only provide `best.pkl`; missing original last checkpoints are listed in the
manifest and are not substituted. Published learning/final-SR metrics
come from recorded training evaluations, rather than substituting best-checkpoint
CPU evaluation. Checkpoints use Python pickle/Torch formats; load trusted files.

## Regenerate data summaries and figures

```bash
python -m latact.transfer_h4_results
python -m latact.transfer_h4_native_results
python -m latact.hammer_source_bestval summarize
python -m latact.motion_distance
python report/plots/transfer_h4/build.py
python report/plots/transfer_ablations/build.py
```

The report plotting scripts use committed CSV snapshots and require a TeX
installation with PGFPlots, TikZ, standalone and Times fonts. The transfer
training modules expose `prepare`, `fit` and `ppo` subcommands; immutable
manifests in `experiments/<study>/` give every job, split and checkpoint path.
Use a new output group for fresh runs so published completion markers and
artifacts stay intact. Resource ownership and cluster paths are deployment
settings, not training hyperparameters.

Run CPU regression checks with:

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s tests
```

`scripts/publish_transfer.py` prepares the release, validates checkpoint/data
provenance, uploads an additive HF pull request and verifies remote hashes.
After restoring the release, `python reproducibility/transfer/verify.py` checks
every downloaded artifact against its SHA256 manifest.
Active GPU-packing benchmarks, operational SSH state and failed hardware
attempts are outside this reproducibility release.

Immutable checkpoint release: https://huggingface.co/theOman/CSC2626_Project/tree/6c30f906ca2136abdaf7db25f6f728d8e791343b/Transfer_checkpoints

Upload pull request: https://huggingface.co/theOman/CSC2626_Project/discussions/3. Files at the immutable revision are usable before the owner merges it.
