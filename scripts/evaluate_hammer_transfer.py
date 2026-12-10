"""Held-out shared-hand reconstruction/prior coverage for Hammer transfer VAEs.

This evaluates eight frozen cores without training or choosing checkpoints.
The Hammer-trained reference is an in-domain validation control.
"""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from latact.action_reps import load_rep
from latact.train_reps import evaluate
from latact.transfer import sha,write_json


def main():
    torch.set_num_threads(1)
    plan=ROOT/'experiments/transfer_suite_v1'
    manifest=json.loads((plan/'manifest.json').read_text())
    jobs=[j for j in manifest['jobs'] if j['kind']=='ppo' and j['study']=='hammer_transfer' and j['seed']==0 and j['representation']]
    byid={j['id']:j for j in manifest['jobs']}
    with np.load(ROOT/'data/hammer_human.npz') as data:
        held=np.random.RandomState(0).permutation(np.unique(data['episode']))[-5:]
        mask=np.isin(data['episode'],held)
        actions=data['actions'][mask,2:];episodes=data['episode'][mask]
    c=np.empty((len(actions),0),np.float32);results={}
    for job in jobs:
        for dep in job['dependencies']:assert (ROOT/byid[dep]['out']/'DONE').exists()
        rep=load_rep(ROOT/job['representation'])
        assert set(rep.meta['source_tasks'])==set(job['sources'])
        control=job['condition']=='target_hammer'
        assert control or 'hammer' not in rep.meta['source_tasks']
        torch.manual_seed(12345)
        metrics=evaluate(rep,actions,c,n_prior=256)
        with torch.no_grad():rec=rep.decode(rep.encode(torch.as_tensor(actions),torch.as_tensor(c)),torch.as_tensor(c)).numpy()
        results[job['condition']]=dict(sources=job['sources'],target_trained_control=control,action_scope='24 shared hand actuators; excludes two direct arm commands',
            target_episodes=held.tolist(),target_frames=len(actions),checkpoint_sha256=sha(ROOT/job['representation']),**metrics,
            zero_action_mse=float(np.mean(actions**2)),per_actuator_mse=np.mean((actions-rec)**2,axis=0).tolist(),
            per_episode_mse={str(int(e)):float(np.mean((actions[episodes==e]-rec[episodes==e])**2)) for e in held})
        print(job['condition'],metrics,flush=True)
    out=ROOT/'runs_gpu/transfer_suite_v1/summary';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'hammer_target_reconstruction.json',results)
    import pandas as pd
    pd.DataFrame([dict(condition=k,**{a:b for a,b in v.items() if a not in ['per_actuator_mse','per_episode_mse']}) for k,v in results.items()]).to_csv(out/'hammer_target_reconstruction.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,metric in zip(axes,['recon_mse','r2','prior_bestN']):
        ax.bar(range(len(results)),[v[metric] for v in results.values()],color=['gray' if v['target_trained_control'] else 'steelblue' for v in results.values()])
        ax.set_xticks(range(len(results)),[k.replace('src_','').replace('_','+') for k in results],rotation=50,ha='right',fontsize=8)
        ax.set_title(metric);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Hammer held-out shared-hand actions; frozen 8D unconditional VAEs\nGray: Hammer-trained in-domain validation reference; source-only models never selected on Hammer')
    fig.savefig(out/'hammer_target_reconstruction.png',dpi=160);fig.savefig(out/'hammer_target_reconstruction.pdf');plt.close(fig)


if __name__=='__main__':main()
