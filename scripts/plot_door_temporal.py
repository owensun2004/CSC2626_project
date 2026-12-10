"""Plot complete Door temporal runs for one fixed seed; no training or evaluation.

python scripts/plot_door_temporal.py --seed 0
Uses raw GPU evaluation SR versus physical environment interactions, including
step-zero evaluation. CPU best-checkpoint scores are a different measurement.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
GROUP='temporal_v1'
STYLE={
    'step':('Single action','#374151','-'),
    'repeat':('Repeat same action ×4','#e69f00','--'),
    'sequence4':('Sequence of 4 actions','#0072b2','-'),
    'sequence8':('Sequence of 8 actions','#009e73','-'),
}


def load(seed):
    path=ROOT/'experiments'/GROUP/'manifest.json'
    manifest=json.loads(path.read_text());rows=[];hashes={};metrics=[]
    jobs=[j for j in manifest['jobs'] if j['kind']=='ppo' and j['task']=='door' and j['seed']==seed]
    assert len(jobs)==26
    for job in jobs:
        d=ROOT/job['out'];assert (d/'DONE').exists(),f'Run is not complete: {job["id"]}'
        a=pd.read_csv(d/'train.csv').sort_values('step')
        assert a.step.is_unique and int(a.step.iloc[-1])==49938432
        assert np.isfinite(a[['step','eval_success']]).all().all()
        assert a.eval_success.between(0,1).all()
        initial=json.loads((d/'initial_eval.json').read_text())
        assert initial['step']==0 and 0<=initial['eval_success']<=1
        meta={k:job[k] for k in ['condition','family','mode','horizon','sigma','zdim','cond']}
        points=[dict(step=0,eval_success=initial['eval_success']),*a.to_dict('records')]
        for r in points:
            rows.append(dict(**meta,seed=seed,complete=True,step=int(r['step']),success=float(r['eval_success'])))
        x=np.array([r['step'] for r in points]);y=np.array([r['eval_success'] for r in points])
        crossed=x[y>=.90]
        metrics.append(dict(**meta,seed=seed,first_observed_90pct_steps=int(crossed[0]) if len(crossed) else None,
                            auc_percent=float(100*np.trapezoid(y,x)/x[-1]),final_success_percent=float(100*y[-1])))
        for p in [d/'train.csv',d/'initial_eval.json',d/'args.json']:
            hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    df=pd.DataFrame(rows)
    assert df.groupby('condition').step.apply(lambda x:x.tolist()).apply(tuple).nunique()==1
    return df,pd.DataFrame(metrics),hashes


def curve(ax,df,condition,stylekey,label=None,**kwargs):
    a=df[df.condition==condition].sort_values('step');assert not a.empty,condition
    name,color,linestyle=STYLE[stylekey]
    ax.plot(a.step.to_numpy()/1e6,100*a.success.to_numpy(),label=label or name,
            color=color,linestyle=linestyle,linewidth=2,marker='o',markersize=3,**kwargs)


def axes_format(axes):
    for ax in np.asarray(axes).flat:
        ax.set(xlim=(0,50),ylim=(-2,103),xticks=[0,10,20,30,40,50],yticks=[0,25,50,75,100])
        ax.grid(alpha=.2)
        ax.axhline(90,color='#9ca3af',linestyle=':',linewidth=.8,zorder=0)


def plot(df,seed,out):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained',sharex=True,sharey=True)
    for ax,sig,label in zip(axes,['0.2','0.37'],['0.2','exp(−1) ≈ 0.368']):
        for suffix,key in [('step','step'),('repeat4','repeat'),('direct4','sequence4'),('direct8','sequence8')]:
            curve(ax,df,f'full_sig{sig}_{suffix}',key)
        ax.set_title(f'Initial action σ = {label}')
        ax.legend(fontsize=9,loc='lower right',framealpha=.9)
    axes_format(axes)
    fig.suptitle(f'Door: full-action PPO sample efficiency · completed seed {seed} only',fontsize=13)
    fig.supxlabel('Physical environment steps (millions)');fig.supylabel('Evaluation success rate (%)')
    fig.text(.5,-.025,'256 deterministic GPU episodes/evaluation · raw points, no smoothing · dotted line: 90% SR',ha='center',fontsize=9)
    for ext in ['png','pdf']:fig.savefig((out/f'door_full_actions_sr_s{seed}').with_suffix('.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout='constrained',sharex=True,sharey=True)
    for row,zdim in enumerate([8,16]):
        for col,cond in enumerate(['none','std']):
            ax=axes[row,col]
            baseline=df[df.condition=='full_sig0.37_step'].sort_values('step')
            ax.plot(baseline.step.to_numpy()/1e6,baseline.success.to_numpy()*100,label='Full actions, H=1, σ≈0.368',
                    color='#9ca3af',linestyle='--',linewidth=1.6,zorder=1)
            curve(ax,df,f'vae{zdim}{cond}_step','step')
            if zdim==8:curve(ax,df,f'vae{zdim}{cond}_repeat4','repeat')
            curve(ax,df,f'vae{zdim}{cond}_chunk4','sequence4',label='Learned VAE chunk, H=4')
            curve(ax,df,f'vae{zdim}{cond}_chunk8','sequence8',label='Learned VAE chunk, H=8')
            ax.set_title(f'z = {zdim} · '+('unconditional decoder' if cond=='none' else 'state-conditioned decoder'))
            ax.legend(fontsize=8,loc='lower right',framealpha=.9)
    axes_format(axes)
    fig.suptitle(f'Door: VAE-action PPO sample efficiency · completed seed {seed} only',fontsize=13)
    fig.supxlabel('Physical environment steps (millions)');fig.supylabel('Evaluation success rate (%)')
    fig.text(.5,-.02,'Latent initial σ = 1 · 256 deterministic GPU episodes/evaluation · no BC · no smoothing or seed averaging',ha='center',fontsize=9)
    for ext in ['png','pdf']:fig.savefig((out/f'door_vae_sr_s{seed}').with_suffix('.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',type=Path,default=Path('media/temporal_v1'));args=p.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    df,metrics,hashes=load(args.seed);plot(df,args.seed,out)
    df.to_csv(out/f'door_sr_curves_s{args.seed}.csv',index=False)
    metrics.to_csv(out/f'door_sample_efficiency_s{args.seed}.csv',index=False)
    (out/f'door_sr_manifest_s{args.seed}.json').write_text(json.dumps(dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),task='door',study=GROUP,seed=args.seed,
        complete_runs=26,plotted_runs=22,pca_runs_in_csv_only=4,
        evaluation='256 deterministic 200-physical-step GPU episodes; approximately every 5M physical steps plus step 0, first update, and final update',
        metric='eval_success, not best-checkpoint CPU success',
        uncertainty='One completed seed per condition; no cross-seed error bars',
        first_90='First recorded evaluation with SR >= 90%; not interpolated and not necessarily sustained',
        auc='Trapezoidal SR area divided by final physical steps, as a percentage; larger means earlier/more sustained success',
        sources_sha256=hashes),indent=2)+'\n')
    print(metrics[metrics.family=='full'][['condition','first_observed_90pct_steps','auc_percent']].to_string(index=False))
    print(metrics[metrics.family=='vae'][['condition','first_observed_90pct_steps','auc_percent']].to_string(index=False))
    print(f'Validated {len(metrics)} complete runs and {len(df)} recorded evaluations; figures saved to {out}')


if __name__=='__main__':main()
