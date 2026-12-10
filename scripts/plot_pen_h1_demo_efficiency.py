"""Shareable H1 Pen success-versus-target-demo figure, including zero-demo controls.

No training/evaluation. Read raw completed PPO logs; aggregate last-three GPU
evaluation success per run, then mean/sample SD over three trials per point.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from full_action_baselines import load_baseline,draw_baseline

ROOT=Path(__file__).resolve().parents[1]
GROUP='pen_vae_selection_v1'
BUDGETS=[0,2,4,8,16,20]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    manifest=json.loads((ROOT/'experiments'/GROUP/'manifest.json').read_text())
    ref=ROOT/f'runs_gpu/{GROUP}/demo_efficiency/pen/vae_pretrained_n2/std/s0/args.json'
    settings=json.loads(ref.read_text())
    fields=['task','obs_mode','num_envs','unroll','epochs','minibatches','lr','gamma','lam','clip',
            'ent_coef','vf_coef','max_grad_norm','init_logstd','hidden','eval_every','eval_envs','reward_version']
    rows=[];hashes={}
    def add(method,budget,seed,out,study,validation_episodes):
        folder=ROOT/out;assert (folder/'DONE').exists(),out
        a=pd.read_csv(folder/'train.csv').sort_values('step')
        args=json.loads((folder/'args.json').read_text())
        assert int(a.step.iloc[-1])==49938432 and a.step.is_unique
        assert np.isfinite(a[['eval_success','eval_return']]).all().all()
        assert a.eval_success.between(0,1).all()
        assert args['seed']==seed
        assert all(args.get(k)==settings.get(k) for k in fields),out
        assert args.get('repeat',1)==1
        assert not any(args.get(k) for k in ['bc_demos','bc_checkpoint','actor_checkpoint'])
        rows.append(dict(method=method,target_training_demos=budget,seed=seed,
            late_success=float(a.eval_success.tail(3).mean()),final_success=float(a.eval_success.iloc[-1]),
            physical_steps=int(a.step.iloc[-1]),study=study,target_validation_episodes=validation_episodes,run=out))
        for path in [folder/'train.csv',folder/'args.json',ROOT/args['rep']]:
            hashes[str(path.relative_to(ROOT))]=sha(path)
    fits={j['id']:j for j in manifest['jobs'] if j['kind']=='adapt_vae'}
    for j in manifest['jobs']:
        if j['kind']!='ppo':continue
        method=j['condition'];assert method in ['vae_scratch','vae_pretrained']
        fit=fits[j['dependencies'][0]]
        assert len(fit['episodes'])==j['budget']
        assert set(fit['episodes']).isdisjoint(fit['validation_episodes'])
        if method=='vae_pretrained':
            assert set(fit['source_tasks'])=={'relocate','door','hammer'}
            assert fit['initialization']=='reps/transfer_pen_v1/src_relocate_door_hammer/vae_none_z8_b0.001.pt'
            assert sha(ROOT/fit['initialization'])==fit['initialization_sha256']
        add(method,j['budget'],j['seed'],j['out'],GROUP,len(fit['validation_episodes']))
    for seed in [0,1,2]:
        add('vae_pretrained',0,seed,f'runs_gpu/transfer_pen_v1/ppo/pen/src_relocate_door_hammer/std/s{seed}',
            'transfer_pen_v1 source-only pilot',0)
        add('vae_scratch',0,seed,f'runs_gpu/random_vae_pen_v1/ppo/pen/vae8random/std/s{seed}',
            'random_vae_pen_v1 frozen random control',0)
    df=pd.DataFrame(rows)
    assert len(df)==36 and df.groupby(['method','target_training_demos']).size().eq(3).all()
    assert sorted(df.target_training_demos.unique())==BUDGETS
    # Independently cross-check the plotted values against each study's summary.
    current=pd.read_csv(ROOT/f'runs_gpu/{GROUP}/summary/rl_per_seed.csv')
    old=pd.read_csv(ROOT/'runs_gpu/transfer_pen_v1/summary/rl_per_seed.csv')
    random=pd.read_csv(ROOT/'runs_gpu/random_vae_pen_v1/summary/rl_per_seed.csv')
    for r in df.itertuples():
        if r.target_training_demos:
            expected=current[(current.method==r.method)&(current.budget==r.target_training_demos)&(current.seed==r.seed)]
        elif r.method=='vae_pretrained':
            expected=old[(old.condition=='src_relocate_door_hammer')&(old.seed==f's{r.seed}')]
        else:expected=random[random.seed==r.seed]
        assert len(expected)==1
        np.testing.assert_allclose(r.late_success,expected.late_success.iloc[0],atol=1e-12)
    summary=df.groupby(['method','target_training_demos']).agg(mean_success=('late_success','mean'),
        sd_success=('late_success','std'),n=('seed','count')).reset_index()
    return df,summary,hashes,{k:settings[k] for k in fields}


def plot(summary,out,baseline):
    plt.rcParams.update({'font.size':16,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(9,5.3),layout='constrained')
    for method,color,label in [('vae_scratch','#2563eb','Random init.'),
                               ('vae_pretrained','#ea580c','Pretrained')]:
        d=summary[summary.method==method].sort_values('target_training_demos')
        x=d.target_training_demos.to_numpy();y=100*d.mean_success.to_numpy();sd=100*d.sd_success.to_numpy()
        ax.plot(x,y,color=color,linewidth=2.8,label=label)
        ax.errorbar(x,y,yerr=sd,color=color,fmt='none',capsize=4,elinewidth=1.3,alpha=.8)
        ax.scatter(x,y,color=color,s=60,zorder=4)
    ax.set(xlim=(-.75,20.75),ylim=(0,106),xticks=BUDGETS,yticks=[0,20,40,60,80,100],
           xlabel='Pen training demos',ylabel='Success rate (%)')
    draw_baseline(ax,baseline)
    ax.grid(axis='y',alpha=.18)
    ax.legend(loc='lower right',frameon=False,fontsize=16)
    ax.set_title('Pen: VAE transfer (H=1)',fontsize=22,pad=14)
    for ext in ['png','pdf','svg']:fig.savefig(out.with_suffix('.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('media/pen_vae_selection_v1'))
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    df,summary,hashes,settings=load();stem=out/'pen_h1_sr_vs_demos'
    df.to_csv(out/'pen_h1_sr_vs_demos_per_seed.csv',index=False)
    summary.to_csv(out/'pen_h1_sr_vs_demos_summary.csv',index=False)
    full,baseline=load_baseline('pen')
    full.to_csv(out/'pen_h1_full_action_baseline.csv',index=False)
    hashes.update(baseline['source_hashes'])
    plot(summary,stem,baseline)
    (out/'pen_h1_sr_vs_demos_manifest.json').write_text(json.dumps(dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),task='pen',horizon=1,latent_dim=8,conditioning='none',
        training_demo_budgets=BUDGETS,trials_per_point=3,ppo_runs=39,vae_ppo_runs=36,full_action_ppo_runs=3,
        full_action_baseline=baseline,physical_steps_per_run=49938432,
        metric='Mean last-three GPU eval_success per run, then mean and ddof=1 SD across trials',
        zero_demo_pretrained='Earlier source-only pilot, using the same unchanged Relocate+Door+Hammer source checkpoint',
        zero_demo_scratch='Frozen, randomly initialized VAE; no source or target fitting',
        target_validation_episodes='0 at zero demos; 5 additional episodes at every positive training budget',
        checkpoint_selection='At positive budgets: lowest Pen validation ELBO over 20000 VAE updates',
        shared_ppo_settings=settings,source_hashes=hashes,plot_script_sha256=sha(Path(__file__))),indent=2)+'\n')
    print(summary.to_string(index=False));print(f'Plotted {len(df)} completed runs: {stem}.png/.pdf/.svg')


if __name__=='__main__':main()
