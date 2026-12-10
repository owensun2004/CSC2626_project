"""Pen few-demo PPO curves from recorded evaluations; no training or policy evaluation.

python scripts/plot_pen_learning.py
Plots include initial evaluation, use actual environment steps, and show mean ±
sample SD across three paired trials without smoothing or interpolation.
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

ROOT=Path(__file__).resolve().parents[1]
METHODS={
    'vae_scratch':('VAE from scratch','#2563eb','-'),
    'vae_pretrained':('Pretrained VAE → adapted','#ea580c','-'),
    'bc_scratch':('BC from scratch → PPO','#15803d','--'),
    'bc_pretrained':('Pretrained BC → adapted → PPO','#9333ea','--'),
}
BUDGETS=[2,4,8,16,20]


def load():
    manifest=json.loads((ROOT/'experiments/transfer_suite_v1/manifest.json').read_text())
    rows=[];hashes={}
    for job in manifest['jobs']:
        if job['kind']!='ppo' or job.get('study')!='demo_efficiency' or job.get('target')!='pen':continue
        folder=ROOT/job['out'];assert (folder/'DONE').exists(),job['id']
        d=pd.read_csv(folder/'train.csv').dropna(subset=['eval_success']).sort_values('step')
        assert int(d.step.iloc[-1])==49938432 and d.step.is_unique
        assert np.isfinite(d[['eval_success','eval_return']]).all().all()
        initial=json.loads((folder/'initial_eval.json').read_text())
        for r in [dict(step=0,eval_success=initial['eval_success'],eval_return=initial['eval_return']),*d.to_dict('records')]:
            rows.append(dict(method=job['condition'],demos=job['budget'],seed=job['seed'],step=int(r['step']),
                             success=float(r['eval_success']),episode_return=float(r['eval_return'])))
        for p in [folder/'train.csv',folder/'initial_eval.json']:
            hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    df=pd.DataFrame(rows)
    assert df.groupby(['method','demos']).seed.nunique().eq(3).all()
    assert len(df.groupby(['method','demos']))==20
    assert df.groupby(['method','demos','step']).size().eq(3).all()
    reference=pd.read_csv(ROOT/'runs_gpu/transfer_suite_v1/summary/rl_per_seed.csv')
    for (method,demos,seed),d in df.groupby(['method','demos','seed']):
        ref=reference[(reference.target=='pen')&(reference.study=='demo_efficiency')&
                      (reference.condition==method)&(reference.budget==demos)&(reference.seed==seed)]
        assert len(ref)==1
        np.testing.assert_allclose(d.success.tail(3).mean(),ref.late_success.iloc[0],atol=1e-12)
    return df,hashes


def plot(df,methods,metric,out):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(13,7.8),layout='constrained',sharex=True,sharey=True)
    scale=100 if metric=='success' else 1
    for ax,budget in zip(axes.flat,BUDGETS):
        for method in methods:
            name,color,style=METHODS[method]
            a=df[(df.method==method)&(df.demos==budget)].groupby('step')[metric].agg(['mean','std']).reset_index()
            x=a.step.to_numpy()/1e6;y=a['mean'].to_numpy()*scale;s=a['std'].to_numpy()*scale
            ax.plot(x,y,label=name,color=color,linestyle=style,linewidth=1.8)
            ax.fill_between(x,y-s,y+s,color=color,alpha=.12)
        ax.set_title(f'{budget} target demonstrations');ax.set_xlim(0,50);ax.set_xticks([0,10,20,30,40,50]);ax.grid(alpha=.2)
        if metric=='success':ax.set_ylim(0,100)
    for ax in axes[1,:2]:ax.tick_params(labelbottom=True)
    legend=axes.flat[-1];legend.axis('off')
    handles,labels=axes.flat[0].get_legend_handles_labels();legend.legend(handles,labels,loc='upper left',frameon=False,fontsize=10)
    legend.text(.02,.40,'Mean ± sample SD across 3 paired trials\nNo smoothing or interpolation\nStep 0 includes the initial evaluation\n\n256 deterministic episodes per evaluation\n50M requested environment steps',transform=legend.transAxes,va='top',fontsize=9,linespacing=1.5)
    fig.suptitle('Pen PPO learning curves: '+('scratch versus pretrained VAE action spaces' if len(methods)==2 else 'BC initialization versus VAE action spaces'),fontsize=14)
    fig.supxlabel('Environment steps (millions)');fig.supylabel('Evaluation success (%)' if metric=='success' else 'Evaluation episode return')
    for extension in ['png','pdf']:fig.savefig(out.with_suffix('.'+extension),dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('media/transfer_suite_v1'));a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    df,hashes=load()
    df.to_csv(out/'pen_ppo_learning_curves.csv',index=False)
    for methods,metric,name in [(['vae_scratch','vae_pretrained'],'success','pen_vae_learning_curves'),
                                (list(METHODS),'success','pen_bc_vae_learning_curves'),
                                (['vae_scratch','vae_pretrained'],'episode_return','pen_vae_return_curves')]:
        plot(df,methods,metric,out/name)
    (out/'pen_learning_manifest.json').write_text(json.dumps(dict(
        task='pen',study='transfer_suite_v1/demo_efficiency',runs=60,vae_runs=30,bc_runs=30,budgets=BUDGETS,seeds=[0,1,2],
        x_axis='Actual environment interactions, including initial evaluation at step 0',
        curves='Mean ± sample standard deviation (ddof=1); no smoothing or interpolation',
        evaluation='256 deterministic 200-step GPU episodes at initialization and approximately every 1M steps',
        vae='Unconditional z8, frozen after 20000 target-supervised updates; source pretraining excludes Pen',
        policy_bc='VAE action-space policies start from scratch; BC policies initialize native-action actor weights',
        source_hashes=hashes),indent=2)+'\n')
    print(f'Validated and plotted {df.groupby(["method","demos","seed"]).ngroups} complete Pen PPO runs, {len(df)} evaluations')


if __name__=='__main__':main()
