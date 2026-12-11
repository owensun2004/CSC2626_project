"""Publish the eight completed unconditional Door/Hammer chunked VAEs.

Use project Python for prepare and .tools/hf-client/bin/python for upload.
Uploads are additive and use a pull request with the existing contributor account.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REPO='theOman/CSC2626_Project'
PREFIX='Door_Hammer_checkpoints'
STAGE=ROOT/'.tools/hf-upload-temporal-unconditional'
PLAN=ROOT/'.tools/hf-temporal-unconditional-plan.json'
RECEIPT=ROOT/'.tools/hf-temporal-unconditional-receipt.json'
SECTION='## Door/Hammer unconditional action-chunking VAEs'
DOCUMENTATION='''

## Door/Hammer unconditional action-chunking VAEs

Eight additional representation checkpoints from `temporal_v1` are available at
`Door_Hammer_checkpoints/reps/temporal_v1/<task>/vae<z>none_H<H>/vae.pt`:

| task | latent dimensions z | chunk lengths H | native actions per step | decoder output dimensions |
|---|---|---|---:|---|
| Door | 8, 16 | 4, 8 | 28 | 112 (H=4), 224 (H=8) |
| Hammer | 8, 16 | 4, 8 | 26 | 104 (H=4), 208 (H=8) |

Each `.pt` contains both encoder and decoder weights, architecture settings,
chunk length, and metadata. Adjacent `args.json` and `metrics.json` files record
training settings, whole-episode splits, reconstruction error, and prior
coverage. These are unconditional VAEs (`cond_mode="none"`, no state input),
not PPO policies. They cover every native actuator, including the task's arm
actuators; they are not the shared-24-action cross-task models.

Training uses the original shared Owen VAE trainer: 20,000 updates, beta 0.001,
AdamW (lr 0.001, weight decay 0.0001), cosine decay, batch 256, and 256-wide,
three-hidden-layer ELU/LayerNorm encoder and decoder networks. Representation
seed and split seed are 0. Each task uses 20 training episodes and five whole
validation episodes `[0, 3, 12, 15, 21]`. The checkpoint with lowest validation
reconstruction-sum-plus-KL loss is restored, checking approximately every 250
updates. The exact winning update was not logged by this original trainer.
Reported reconstruction metrics are on those validation episodes used for
selection; prior coverage uses 64 samples. Reconstruction loss sums over all
H actions with beta unchanged. Chunk windows stay inside an episode and repeat
its last action for end padding. Decoded actions have temporal order t, t+1, ….

Download these eight VAEs and their metadata:

```bash
hf download theOman/CSC2626_Project --include "Door_Hammer_checkpoints/reps/temporal_v1/*" "Door_Hammer_checkpoints/temporal_v1/*" --local-dir hf_ckpt
cp -r hf_ckpt/Door_Hammer_checkpoints/reps .
```

Load in the code repository:

```python
import torch
from latact.action_reps import load_rep

rep = load_rep("reps/temporal_v1/door/vae8none_H4/vae.pt")
with torch.no_grad():
    flat = rep.decode(torch.zeros(1, rep.dim), torch.empty(1, 0))
    sequence = flat.reshape(1, rep.chunk, rep.act_dim)  # (1, 4, 28)
# Execute sequence[:, 0], then sequence[:, 1], etc.; do not repeat one vector.
```

`Door_Hammer_checkpoints/temporal_v1/manifest.json` records per-file SHA256 hashes,
dataset hashes, dimensions, and encode/decode checks. The original experiment's
config and source hashes are beside it. These eight checkpoints supplement the
12 single-step representations under `reps/<task>/extension_v1/`.
'''


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public(path):
    with urllib.request.urlopen('https://huggingface.co/'+path,timeout=40) as r:return r.read()


def prepare():
    import numpy as np
    import torch
    from latact.action_reps import load_rep
    from latact.demos import load_demos
    from latact.train_reps import chunkify
    torch.set_num_threads(1)
    base=json.loads(public('api/models/'+REPO))['sha']
    readme=public(f'{REPO}/raw/{base}/README.md').decode()
    assert SECTION not in readme, 'Already documented; inspect the remote before preparing another upload'
    STAGE.mkdir(parents=True,exist_ok=True)
    (STAGE/'README.md').write_text(readme.rstrip()+DOCUMENTATION+'\n')
    files={};checks=[]
    for task,native in [('door',28),('hammer',26)]:
        data=load_demos(str(ROOT/f'data/{task}_human.npz'),'none',val_episodes=5,seed=0)
        for z in [8,16]:
            for h in [4,8]:
                source=Path(f'reps/temporal_v1/{task}/vae{z}none_H{h}')
                assert (ROOT/source/'DONE').exists()
                rep=load_rep(ROOT/source/'vae.pt')
                assert (rep.dim,rep.act_dim,rep.chunk,rep.cond_mode)==(z,native,h,'none')
                assert rep.meta['checkpoint_selection']=='source_validation_elbo'
                assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
                a=torch.as_tensor(chunkify(data['val'],h)['a'][:16]);c=torch.empty(len(a),0)
                with torch.no_grad():
                    latent=rep.encode(a,c);decoded=rep.decode(latent,c)
                assert latent.shape==(16,z) and decoded.shape==(16,h*native)
                assert torch.isfinite(latent).all() and torch.isfinite(decoded).all()
                args=json.loads((ROOT/source/'args.json').read_text())
                assert len(args['train_episodes'])==20 and set(args['val_episodes'])=={0,3,12,15,21}
                assert set(args['train_episodes']).isdisjoint(args['val_episodes'])
                checks.append(dict(task=task,latent_dim=z,chunk=h,native_action_dim=native,decoder_outputs=native*h,
                    cond_mode='none',finite_parameters=True,encode_decode_verified=True,
                    dataset_sha256=args['job']['dataset_sha256'],checkpoint=str(Path(PREFIX)/source/'vae.pt')))
                for name in ['vae.pt','args.json','metrics.json']:
                    rel=Path(PREFIX)/source/name;dest=STAGE/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(ROOT/source/name,dest)
                    files[str(rel)]=dict(sha256=sha(dest),bytes=dest.stat().st_size)
    for name in ['config.json','source_hashes.json']:
        rel=Path(PREFIX)/'temporal_v1'/name;dest=STAGE/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'experiments/temporal_v1'/name,dest)
        files[str(rel)]=dict(sha256=sha(dest),bytes=dest.stat().st_size)
    manifest=Path(PREFIX)/'temporal_v1/manifest.json'
    (STAGE/manifest).write_text(json.dumps(dict(format_version=1,repo_id=REPO,study='temporal_v1',checkpoint_count=8,
        conditioning='none',checkpoint_selection='best_validation_elbo',exact_best_update_logged=False,
        validation_role='used_for_checkpoint_selection_not_independent_test',files=files,checkpoints=checks),indent=2)+'\n')
    paths=['README.md',*files,str(manifest)]
    assert {str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file()}==set(paths)
    plan=dict(repo_id=REPO,base_commit=base,stage=str(STAGE),checkpoint_count=8,
        paths={p:sha(STAGE/p) for p in paths},bytes=sum((STAGE/p).stat().st_size for p in paths))
    PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({k:v for k,v in plan.items() if k!='paths'},indent=2))


def upload():
    from huggingface_hub import HfApi,CommitOperationAdd,hf_hub_download
    api=HfApi();print('Authenticated account:',api.whoami()['name'],flush=True)
    plan=json.loads(PLAN.read_text())
    assert all(sha(STAGE/p)==digest for p,digest in plan['paths'].items())
    before=api.model_info(REPO,files_metadata=True)
    receipt=json.loads(RECEIPT.read_text()) if RECEIPT.exists() else None
    if receipt:
        assert receipt['plan_paths']==plan['paths']
        print('Reusing the saved upload; no duplicate PR',flush=True)
    else:
        assert before.sha==plan['base_commit'],'Remote changed; prepare again'
        existing={s.rfilename for s in before.siblings}
        assert not (set(plan['paths'])-{'README.md'})&existing,'Destination files already exist'
        result=api.create_commit(REPO,repo_type='model',parent_commit=plan['base_commit'],create_pr=True,
            operations=[CommitOperationAdd(path_in_repo=p,path_or_fileobj=STAGE/p) for p in plan['paths']],
            commit_message='Add unconditional Door/Hammer H4/H8 VAE checkpoints',
            commit_description='Eight completed encoder/decoder checkpoints (latent 8/16, H4/H8), exact training settings, validation metrics, source provenance, SHA256 manifest, and loading instructions. Existing artifacts are preserved.')
        receipt=dict(commit=result.oid,pr_url=result.pr_url,pr_revision=result.pr_revision,plan_paths=plan['paths'])
        RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n')
        print('Uploaded:',receipt['pr_url'],flush=True)
    after=api.model_info(REPO,revision=receipt['commit'],files_metadata=True)
    old={s.rfilename:s.blob_id for s in before.siblings if s.rfilename!='README.md'}
    new={s.rfilename:s.blob_id for s in after.siblings}
    assert all(new.get(p)==digest for p,digest in old.items()),'Existing artifacts changed'
    for p,digest in plan['paths'].items():
        downloaded=hf_hub_download(REPO,p,revision=receipt['commit'],cache_dir=str(ROOT/'.tools/hf-verify-temporal'))
        assert sha(downloaded)==digest,p
    report=dict(repo_id=REPO,status='uploaded_and_verified_pending_merge',checkpoint_count=8,upload_files=len(plan['paths']),
        commit=receipt['commit'],pr_url=receipt['pr_url'],existing_files_unchanged_verified=len(old),
        url=f'https://huggingface.co/{REPO}/tree/{receipt["commit"]}/{PREFIX}/reps/temporal_v1')
    (ROOT/'logs/huggingface-temporal-unconditional.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','upload']);a=p.parse_args()
    if a.action=='prepare':prepare()
    else:upload()
