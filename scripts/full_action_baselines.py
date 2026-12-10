"""Audited completed H1 native-action PPO references; no demonstrations or BC."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RUNS={
    'pen':'runs_gpu/week1/pen/full/std',
    'relocate':'runs_gpu/week3_sigma/relocate/full_sig0.2/std',
    'door':'runs_gpu/week3_dh/door/full/std',
    'hammer':'runs_gpu/week3_dh/hammer/full/std',
}


def load_baseline(task):
    rows=[];hashes={}
    for seed in [0,1,2]:
        folder=ROOT/RUNS[task]/f's{seed}';assert (folder/'DONE').exists()
        a=json.loads((folder/'args.json').read_text());d=pd.read_csv(folder/'train.csv')
        expected=dict(task=task,obs_mode='std',rep='full',seed=seed,total_steps=50000000,
                      num_envs=4096,unroll=32,epochs=4,minibatches=32,hidden='512,256,128')
        assert all(a.get(k)==v for k,v in expected.items())
        assert a.get('repeat',1)==1
        assert not any(a.get(k) for k in ['bc_demos','bc_checkpoint','actor_checkpoint'])
        assert int(d.step.iloc[-1])==49938432 and np.isfinite(d.eval_success).all()
        rows.append(dict(task=task,seed=seed,success=float(d.eval_success.tail(3).mean()),
            final_success=float(d.eval_success.iloc[-1]),initial_sigma=float(np.exp(a['init_logstd'])),
            eval_every=a['eval_every'],run=str(folder.relative_to(ROOT)),
            reward_version=a.get('reward_version','not_recorded_in_legacy_run')))
        for p in [folder/'args.json',folder/'train.csv']:
            hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    per_seed=pd.DataFrame(rows)
    stats=dict(task=task,mean_success=float(per_seed.success.mean()),sd_success=float(per_seed.success.std()),
               n=3,initial_sigma=rows[0]['initial_sigma'],eval_every=rows[0]['eval_every'],
               result_author='Owen',
               source_repo_revision='7530fbe',
               source=RUNS[task],metric='Mean of last three GPU evaluation SR values per seed',source_hashes=hashes)
    return per_seed,stats


def draw_baseline(ax,stats):
    mean=100*stats['mean_success'];sd=100*stats['sd_success']
    ax.axhspan(max(0,mean-sd),min(100,mean+sd),color='#374151',alpha=.07,zorder=0)
    ax.axhline(mean,color='#374151',linestyle='--',linewidth=2,label='Full-action PPO',zorder=1)
