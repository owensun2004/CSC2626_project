"""Prepare, upload and verify the completed transfer reproducibility release.

prepare: run with the project Python. upload/verify: use the isolated HF client.
No credentials are stored in the stage or manifests. Existing HF files are preserved.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = 'theOman/CSC2626_Project'
PREFIX = 'Transfer_checkpoints'
STAGE = ROOT / '.tools/hf-upload-transfer'
PLAN = ROOT / '.tools/hf-transfer-plan.json'
RECEIPT = ROOT / '.tools/hf-transfer-receipt.json'
GROUPS = ['transfer_pen_v1', 'pen_vae_selection_v1', 'pen_chunk_transfer_v1',
          'transfer_h1_all_v1', 'transfer_h4_all_v1', 'transfer_h4_native_v1',
          'hammer_source_only_h4_bestval_v2']
POLICY_FILES = ['args.json', 'best.pkl', 'last.pkl', 'representation.pt', 'train.csv',
                'initial_eval.json', 'launch.json', 'cpu_eval.json', 'bc_metrics.json', 'log.txt', 'DONE']
FIT_FILES = ['vae.pt', 'args.json', 'metrics.json', 'learning.json', 'DONE']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(code_checkout):
    import numpy as np
    import pandas as pd
    import requests
    import torch
    from latact.action_reps import load_payload

    torch.set_num_threads(1)
    client = requests.Session()
    metadata = client.get(f'https://huggingface.co/api/models/{REPO}', timeout=40)
    metadata.raise_for_status()
    base = metadata.json()['sha']
    runs = set()
    for name in ['runs_gpu/transfer_h4_all_v1/summary/rl_per_seed.csv',
                 'runs_gpu/transfer_h4_native_v1/summary/rl_per_seed.csv',
                 'runs_gpu/hammer_source_only_h4_bestval_v2/summary/per_seed.csv',
                 'sites/adroit-transfer-results/dist/data/main-h4-per-seed.csv']:
        runs.update(pd.read_csv(ROOT / name).run.dropna())
    for group in ['pen_vae_selection_v1', 'pen_chunk_transfer_v1']:
        manifest = json.loads((ROOT / f'experiments/{group}/manifest.json').read_text())
        runs.update(j['out'] for j in manifest['jobs'] if j['kind'] == 'ppo')
    runs.update(str(p.parent.relative_to(ROOT)) for p in
                (ROOT / 'runs_gpu/transfer_pen_v1/ppo/pen').glob('*/std/s*/DONE'))
    paths, fit_dirs, dataset_paths = set(), set(), set()
    references, own = [], []

    def discover(value):
        if isinstance(value, dict):
            for item in value.values(): discover(item)
        elif isinstance(value, list):
            for item in value: discover(item)
        elif isinstance(value, str) and not value.startswith('/'):
            if value.startswith('reps/') and value.endswith('.json') and (ROOT/value).exists():
                paths.add(value)
            if value.startswith('reps/') and value.endswith('.pt'):
                p = Path(value)
                if (ROOT / p).exists():
                    paths.add(p.as_posix());fit_dirs.add(p.parent.as_posix())
            elif value.startswith('data/') and value.endswith('.npz') and (ROOT / value).exists():
                dataset_paths.add(value)

    for group in GROUPS:
        folder = ROOT / 'experiments' / group
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix in ['.json', '.txt', '.md']:
                paths.add(str(p.relative_to(ROOT)))
                if p.suffix == '.json': discover(json.loads(p.read_text()))
        if group != 'transfer_pen_v1':
            audit = json.loads((ROOT / f'runs_gpu/{group}/summary/validation.json').read_text())
            assert audit['checks_passed'], group
        for p in (ROOT / 'runs_gpu' / group / 'summary').glob('*'):
            if p.is_file() and p.suffix in ['.json', '.csv', '.png', '.pdf']:
                paths.add(str(p.relative_to(ROOT)))
    external_groups = {'week1', 'week3_sigma', 'week3_dh', 'week3_pen'}
    for run in sorted(runs):
        external = Path(run).parts[1] in external_groups
        (references if external else own).append(run)
        if not external:
            assert (ROOT / run / 'DONE').exists(), run
            assert (ROOT / run / 'best.pkl').exists() and (ROOT / run / 'last.pkl').exists(), run
        for name in POLICY_FILES:
            p = ROOT / run / name
            if p.exists():
                paths.add(str(p.relative_to(ROOT)))
                if name in ['args.json', 'launch.json']: discover(json.loads(p.read_text()))
        if external:
            for name in ['best.pkl', 'last.pkl']:
                paths.add(str(Path(run) / name))
        else:
            p = ROOT / run / 'representation.pt'
            if p.exists():
                payload = torch.load(p, map_location='cpu', weights_only=True)
                discover(payload.get('meta', {}))
                rep = load_payload(payload)
                assert all(torch.isfinite(v).all() for v in rep.state_dict().values()), run
                core = payload['shared'] if payload['kind'] == 'hybrid' else payload
                selection = core.get('meta', {}).get('checkpoint_selection')
                assert selection != 'fixed_final', (run, selection)
    # Follow source-initialization dependencies, including reused source-only priors.
    seen = set()
    while fit_dirs - seen:
        rel = sorted(fit_dirs-seen)[0];seen.add(rel)
        if rel.startswith('reps/hammer_source_only_h4_v1/'):
            # Only explicitly referenced selection_vae.pt files may be reused
            # from this superseded directory; its final refits are not valid.
            continue
        for name in FIT_FILES:
            p = ROOT / rel / name
            if p.exists():
                paths.add(str(p.relative_to(ROOT)))
                if name in ['args.json', 'metrics.json']: discover(json.loads(p.read_text()))
    excluded_weights = []
    for rel in sorted(paths):
        if rel.startswith('reps/') and rel.endswith('.pt'):
            payload = torch.load(ROOT / rel, map_location='cpu', weights_only=True)
            meta = payload.get('meta', {})
            if meta.get('checkpoint_selection') == 'fixed_final' or meta.get('refit_all_source_demos'):
                paths.remove(rel);excluded_weights.append(rel)
    paths.update(dataset_paths)
    paths.update(f'data/{t}_human.npz' for t in ['pen', 'relocate', 'door', 'hammer'])
    # Include the exact historical source snapshots used for the completed jobs.
    snapshots = ['transfer-h4-native-v1-source.tar.gz', 'hammer-source-bestval-v2-source.tar.gz',
                 'pen-vae-selection-v1-source.tar.gz', 'pen-chunk-transfer-v1-source.tar.gz',
                 'transfer-h1-all-v1-source.tar.gz', 'transfer-h4-all-v1-source.tar.gz',
                 'transfer-suite-v1-source.tar.gz']
    STAGE.mkdir(parents=True, exist_ok=True)
    entries = {}
    missing_optional_references = []
    for rel in sorted(paths):
        original = ROOT / rel
        dest = STAGE / PREFIX / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if original.exists():
            if not dest.exists() or sha(dest) != sha(original): shutil.copy2(original, dest)
        else:
            response = client.get(f'https://huggingface.co/{REPO}/resolve/{base}/Owen_checkpoints/{rel}', timeout=90)
            if response.status_code == 404 and rel.endswith('/last.pkl'):
                missing_optional_references.append(rel)
                continue
            response.raise_for_status();dest.write_bytes(response.content)
        entries[f'{PREFIX}/{rel}'] = dict(sha256=sha(dest), bytes=dest.stat().st_size)
    # Resolve missing original Owen decoder files into the same restored layout.
    for run in references:
        args = json.loads((STAGE / PREFIX / run / 'args.json').read_text())
        rel = args.get('rep', '')
        if rel.startswith('reps/') and rel.endswith('.pt') and f'{PREFIX}/{rel}' not in entries:
            dest = STAGE / PREFIX / rel;dest.parent.mkdir(parents=True, exist_ok=True)
            response = client.get(f'https://huggingface.co/{REPO}/resolve/{base}/Owen_checkpoints/{rel}', timeout=90)
            response.raise_for_status();dest.write_bytes(response.content)
            entries[f'{PREFIX}/{rel}'] = dict(sha256=sha(dest), bytes=dest.stat().st_size)
    for name in snapshots:
        source = ROOT / '.tools' / name
        if source.exists():
            dest = STAGE / PREFIX / 'source_snapshots' / name;dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            entries[str(dest.relative_to(STAGE))] = dict(sha256=sha(dest), bytes=dest.stat().st_size)
    code_commit = subprocess.check_output(['git', '-C', str(code_checkout), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = dict(format_version=1, code_commit=code_commit, code_repository='owensun2004/CSC2626_project',
                    groups=GROUPS, own_policies=len(own), reused_owen_policies=len(references),
                    policy_runs=sorted(runs), own_policy_runs=own, reused_owen_runs=references,
                    per_group=dict(Counter(Path(p).parts[1] for p in runs)), files=entries,
                    excluded_invalid_weight_paths=excluded_weights,
                    missing_original_owen_last_checkpoints=missing_optional_references,
                    owen_reference_revision=base,
                    protocol_note='Historical published cohorts vary both VAE and PPO seeds; Owen N20 references hold VAE seed0 fixed. No later fixed-VAE reruns included.',
                    excluded='Superseded all-demo-refit Hammer batch, legacy target fixed-final VAEs, failed attempts, smoke tests, active packing benchmarks.')
    manifest_path = STAGE / PREFIX / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    readme = (code_checkout / 'reproducibility/transfer/README.md').read_text()
    readme += f'\nExact code snapshot: https://github.com/owensun2004/CSC2626_project/tree/{code_commit}\n'
    (STAGE / PREFIX / 'README.md').write_text(readme)
    response = client.get(f'https://huggingface.co/{REPO}/raw/{base}/README.md', timeout=40)
    response.raise_for_status();card = response.text
    heading = '## Transfer experiment reproducibility release'
    if heading not in card:
        card += f'\n\n{heading}\n\n`{PREFIX}/` contains Kirill’s completed transfer policies, VAE checkpoints, processed data, exact settings, source snapshots and SHA256 manifest. See [{PREFIX}/README.md]({PREFIX}/README.md). Existing Owen and Door/Hammer artifacts are unchanged.\n'
    (STAGE / 'README.md').write_text(card)
    expected = {*entries, f'{PREFIX}/manifest.json', f'{PREFIX}/README.md', 'README.md'}
    actual = {str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file()}
    assert actual == expected, ('unexpected stage files', actual-expected)
    plan = dict(repo_id=REPO, prefix=PREFIX, stage=str(STAGE), base_commit=base, code_commit=code_commit,
                files={p:sha(STAGE/p) for p in sorted(expected)},
                own_policies=len(own), reference_policies=len(references),
                bytes=sum((STAGE/p).stat().st_size for p in expected))
    PLAN.write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps({k:v for k,v in plan.items() if k!='files'}, indent=2), flush=True)
    print('Upload files:', len(expected), flush=True)


def upload(verify_only=False):
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
    api = HfApi()
    plan = json.loads(PLAN.read_text())
    assert all(sha(STAGE/p)==digest for p,digest in plan['files'].items())
    if RECEIPT.exists():
        receipt = json.loads(RECEIPT.read_text());assert receipt['plan_files']==plan['files']
    else:
        assert not verify_only
        before = api.model_info(REPO, files_metadata=True)
        assert before.sha == plan['base_commit'], 'HF changed; refresh the prepared release before uploading.'
        assert not any(s.rfilename.startswith(PREFIX+'/') for s in before.siblings), 'Existing release must be reconciled, not overwritten.'
        result = api.create_commit(REPO, repo_type='model', parent_commit=plan['base_commit'], create_pr=True,
            operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=STAGE/p) for p in plan['files']],
            commit_message='Add transfer experiment checkpoints and reproducibility artifacts',
            commit_description='Completed transfer policies and frozen VAEs, processed data and demonstration splits, per-seed metrics, archived source snapshots and SHA256 manifest. Historical seed protocols and reused Owen references are labeled; superseded model fits are excluded.')
        receipt = dict(commit=result.oid, pr_url=result.pr_url, pr_revision=result.pr_revision, plan_files=plan['files'])
        RECEIPT.write_text(json.dumps(receipt, indent=2)+'\n')
    print('Uploaded release:', receipt['pr_url'], flush=True)
    before = api.model_info(REPO, revision=plan['base_commit'], files_metadata=True)
    after = api.model_info(REPO, revision=receipt['commit'], files_metadata=True)
    old = {s.rfilename:s.blob_id for s in before.siblings if s.rfilename not in ['README.md', '.gitattributes']}
    new = {s.rfilename:s for s in after.siblings}
    assert all(new[p].blob_id==digest for p,digest in old.items())
    # HF may append path-specific LFS entries when receiving new image files.
    attr_paths = [hf_hub_download(REPO, '.gitattributes', revision=rev,
                  cache_dir=ROOT/'.tools/hf-verify-transfer') for rev in [plan['base_commit'], receipt['commit']]]
    old_attributes, new_attributes = [Path(p).read_text() for p in attr_paths]
    assert new_attributes.startswith(old_attributes)
    added_attributes = new_attributes[len(old_attributes):].splitlines()
    assert all(not line or line.startswith(PREFIX+'/') for line in added_attributes)
    verified = 0
    lfs_verified = 0
    git_verified = 0
    for path,digest in plan['files'].items():
        remote = new[path]
        lfs_sha = getattr(remote.lfs, 'sha256', None) if remote.lfs else None
        if lfs_sha:
            assert lfs_sha==digest, path
            lfs_verified += 1
        else:
            content = (STAGE/path).read_bytes()
            blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
            assert remote.blob_id==blob, path
            git_verified += 1
        verified += 1
    # Independently download representative frozen decoders and policy weights.
    samples = [p for p in plan['files'] if p.endswith('/representation.pt')][:3]
    samples += [p for p in plan['files'] if p.endswith('/best.pkl')][:3]
    for path in samples:
        downloaded = hf_hub_download(REPO, path, revision=receipt['commit'], cache_dir=ROOT/'.tools/hf-verify-transfer')
        assert sha(downloaded)==plan['files'][path], path
    report = dict(status='uploaded_and_verified_pending_owner_merge', repo_id=REPO, prefix=PREFIX,
                  code_commit=plan['code_commit'], commit=receipt['commit'], pr_url=receipt['pr_url'],
                  url=f'https://huggingface.co/{REPO}/tree/{receipt["commit"]}/{PREFIX}',
                  own_policies=plan['own_policies'], reference_policies=plan['reference_policies'],
                  files_verified=verified, lfs_sha256_verified=lfs_verified, git_blob_sha1_verified=git_verified,
                  automatic_lfs_entries_added=len([x for x in added_attributes if x]),
                  independent_sample_downloads=len(samples), existing_files_unchanged=len(old), bytes=plan['bytes'])
    (ROOT/'logs/huggingface-transfer-release.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'upload', 'verify'])
    parser.add_argument('--code-checkout', type=Path, default=ROOT/'.tools/transfer-release')
    args = parser.parse_args()
    if args.mode == 'prepare': prepare(args.code_checkout)
    else: upload(args.mode == 'verify')
