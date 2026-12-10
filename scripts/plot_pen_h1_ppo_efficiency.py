"""Raw-action versus pretrained-VAE PPO learning curves, with all demo budgets.

Uses completed GPU evaluation logs, including step zero, without smoothing,
interpolation, checkpoint selection, or additional policy evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from full_action_baselines import RUNS as FULL_ACTION_RUNS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'media/pen_vae_selection_v1'
BUDGETS=[0,2,4,8,16,20]


def load(horizon=1):
    rows=[];metrics=[];hashes={}
    reference=json.loads((ROOT/'runs_gpu/pen_vae_selection_v1/demo_efficiency/pen/vae_pretrained_n2/std/s0/args.json').read_text())
    match=['task','obs_mode','total_steps','num_envs','epochs','minibatches','lr','gamma','lam','clip',
           'ent_coef','vf_coef','max_grad_norm','hidden','eval_envs']
    def add(method,budget,seed,path):
        folder=ROOT/path;assert (folder/'DONE').exists()
        args=json.loads((folder/'args.json').read_text());a=pd.read_csv(folder/'train.csv').sort_values('step')
        assert all(args.get(k)==reference.get(k) for k in match)
        active_horizon=1 if method=='full' else horizon
        assert args['unroll']==32//active_horizon
        assert args['num_envs']*args['unroll']*active_horizon==131072
        assert args['seed']==seed and args.get('repeat',1)==1
        assert not any(args.get(k) for k in ['bc_demos','bc_checkpoint','actor_checkpoint'])
        assert args['rep']=='full' if method=='full' else args['rep']!='full'
        assert np.isclose(args['init_logstd'],0)
        assert args['eval_every']==(5000000 if method=='full' else 1000000)
        if method!='full':assert args['reward_version']==reference['reward_version']
        assert int(a.step.iloc[-1])==49938432 and a.step.is_unique
        assert np.isfinite(a.eval_success).all() and a.eval_success.between(0,1).all()
        initial_path=folder/'initial_eval.json'
        if initial_path.exists():
            initial=json.loads(initial_path.read_text())
            x=np.r_[0,a.step.to_numpy()];y=np.r_[initial['eval_success'],a.eval_success.to_numpy()]
        else:
            # Owen's archived raw-action runs did not log step-zero evaluation.
            x=a.step.to_numpy();y=a.eval_success.to_numpy()
            assert x[0]==131072
        assert np.all(np.diff(x)>0)
        for step,sr in zip(x,y):rows.append(dict(method=method,demos=budget,seed=seed,step=int(step),success=float(sr)))
        first=x[y>=.9]
        sustained=[x[i] for i in range(len(x)) if np.all(y[i:]>=.9)]
        common=x>=131072
        metrics.append(dict(method=method,demos=budget,seed=seed,
            normalized_auc_percent=float(100*np.trapezoid(y[common],x[common])/(x[-1]-131072)),
            first_90_msteps=float(first[0]/1e6) if len(first) else np.nan,
            sustained_90_msteps=float(sustained[0]/1e6) if sustained else np.nan,
            late_success_percent=float(y[-3:].mean()*100),run=path))
        for p in [folder/'args.json',folder/'train.csv',*([initial_path] if initial_path.exists() else [])]:
            hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for seed in range(3):
        add('full',-1,seed,f'{FULL_ACTION_RUNS["pen"]}/s{seed}')
        for n in (BUDGETS if horizon==1 else BUDGETS[1:]):
            if horizon==1:
                path=f'runs_gpu/transfer_pen_v1/ppo/pen/src_relocate_door_hammer/std/s{seed}' if n==0 else \
                    f'runs_gpu/pen_vae_selection_v1/demo_efficiency/pen/vae_pretrained_n{n}/std/s{seed}'
            else:
                path=f'runs_gpu/pen_chunk_transfer_v1/demo_efficiency/pen/vae_pretrained_H{horizon}_n{n}/std/s{seed}'
            add('pretrained',n,seed,path)
    df=pd.DataFrame(rows);m=pd.DataFrame(metrics)
    assert len(m)==(21 if horizon==1 else 18) and df.groupby(['method','demos','step']).size().eq(3).all()
    summary=[]
    for (method,n),g in m.groupby(['method','demos']):
        summary.append(dict(method=method,demos=n,trials=3,
            auc_mean=g.normalized_auc_percent.mean(),auc_sd=g.normalized_auc_percent.std(),
            first_90_mean_msteps=g.first_90_msteps.mean() if g.first_90_msteps.notna().all() else np.nan,
            sustained_90_mean_msteps=g.sustained_90_msteps.mean() if g.sustained_90_msteps.notna().all() else np.nan,
            seeds_reaching_90=int(g.first_90_msteps.notna().sum()),
            seeds_sustaining_90=int(g.sustained_90_msteps.notna().sum()),
            late_success_mean=g.late_success_percent.mean(),late_success_sd=g.late_success_percent.std()))
    return df,m,pd.DataFrame(summary),hashes


def line(ax,df,method,n,label):
    d=df[(df.method==method)&(df.demos==n)].groupby('step').success.agg(['mean','std']).reset_index()
    x=d.step.to_numpy()/1e6;y=d['mean'].to_numpy()*100;s=d['std'].to_numpy()*100
    color='#374151' if method=='full' else '#ea580c'
    ax.plot(x,y,color=color,linewidth=2.6,linestyle='--' if method=='full' else '-',label=label)
    ax.fill_between(x,np.maximum(0,y-s),np.minimum(100,y+s),color=color,alpha=.13,linewidth=0)


def format_axes(ax):
    ax.set(xlim=(0,50),ylim=(0,103),xticks=[0,10,20,30,40,50],yticks=[0,25,50,75,100])
    ax.grid(axis='y',alpha=.18)


def save(fig,stem,out=OUT):
    for ext in ['png','pdf','svg']:fig.savefig(out/(stem+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--horizon',type=int,choices=[1,4,8],default=1)
    h=p.parse_args().horizon
    out=OUT if h==1 else ROOT/'media/pen_chunk_transfer_v1'
    out.mkdir(parents=True,exist_ok=True);df,per_seed,summary,hashes=load(h)
    budgets=BUDGETS if h==1 else BUDGETS[1:]
    stem=f'pen_h{h}_ppo_efficiency'
    plt.rcParams.update({'font.size':15,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(9,5.3),layout='constrained')
    baseline_label='Full-action PPO' if h==1 else 'Full-action PPO (H=1)'
    line(ax,df,'full',-1,baseline_label);line(ax,df,'pretrained',2,'Pretrained VAE · 2 demos')
    format_axes(ax);ax.set(xlabel='Environment steps (millions)',ylabel='Success rate (%)',title=f'Pen: PPO sample efficiency (H={h})')
    ax.legend(loc='lower right',frameon=False,fontsize=14)
    save(fig,stem+'_2demos',out)
    plt.rcParams.update({'font.size':12})
    fig,axes=plt.subplots(2,3,figsize=(12,7.4),layout='constrained',sharex=True,sharey=True)
    for ax,n in zip(axes.flat,budgets):
        line(ax,df,'full',-1,baseline_label);line(ax,df,'pretrained',n,'Pretrained VAE')
        format_axes(ax);ax.set_title(f'{n} target training demos')
    if h==1:axes.flat[0].legend(loc='lower right',frameon=False,fontsize=11)
    else:
        axes.flat[-1].axis('off')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles,labels,loc='center',frameon=False,fontsize=14)
    fig.suptitle(f'Pen: PPO sample efficiency (H={h})',fontsize=19)
    fig.supxlabel('Environment steps (millions)');fig.supylabel('Success rate (%)')
    save(fig,stem+'_all_demos',out)
    df.to_csv(out/(stem+'_curves.csv'),index=False)
    per_seed.to_csv(out/(stem+'_per_seed.csv'),index=False)
    summary.to_csv(out/(stem+'_summary.csv'),index=False)
    (out/(stem+'_manifest.json')).write_text(json.dumps(dict(
        task='pen',horizon=h,baseline_horizon=1,conditioning='none',latent_dim=8,completed_runs=len(per_seed),seeds=[0,1,2],
        plot='Mean ± sample SD, no smoothing or interpolation; bands clipped to physical 0–100% range',
        observations='std',policy_bc=False,full_initial_sigma=1,vae_initial_sigma=1,
        baseline_author='Owen',baseline_source=FULL_ACTION_RUNS['pen'],
        evaluation_cadence='Owen full-action baseline every 5M steps; transfer VAEs every 1M steps. Compare recorded physical steps without resampling.',
        x_axis='Physical target-environment interactions; excludes offline source/target VAE training data and compute',
        demos='Positive budgets exclude 5 additional target validation episodes; source pretraining excludes Pen',
        temporal_protocol='Physical rollout batch 131072; unroll 32/H; gamma .99 per physical step, lambda .95 per decision',
        interpretation='Chunked-versus-single-action comparison includes temporal-control differences; not an isolated pretraining ablation',
        area_metric='Trapezoidal SR area over the common recorded interval 131072–49938432 physical steps, divided by that interval length, reported in percent',
        initial_evaluation='Step zero shown only where recorded; Owen raw-action archive begins at step 131072',
        threshold_metric='First observed evaluation >=90%; sustained threshold requires all remaining recorded evaluations >=90%',
        missing_threshold='Mean is omitted if any seed fails to reach/sustain 90%; reached counts are reported',
        source_hashes=hashes),indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__=='__main__':main()
