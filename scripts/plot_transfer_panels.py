"""Presentation panels with completed full-action H1 PPO baselines.

Only plot VAE points after all three seeds finish. Incomplete tasks are labeled
running. Baselines and provenance remain fixed as new transfer results arrive.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from full_action_baselines import load_baseline,draw_baseline
from plot_pen_h1_demo_efficiency import load as load_pen

TASKS=['pen','relocate','door','hammer']
METHODS=[('vae_scratch','#2563eb','Random init.'),('vae_pretrained','#ea580c','Pretrained')]


def style(ax,title):
    ax.set(title=title,xlim=(-.7,20.7),ylim=(-3,106),xticks=[0,2,4,8,16,20],yticks=[0,25,50,75,100])
    ax.grid(axis='y',alpha=.18)


def curves(ax,data):
    for method,color,label in METHODS:
        d=data[(data.method==method)&(data.n==3)].sort_values('budget')
        if not d.empty:
            ax.errorbar(d.budget,100*d['mean'],yerr=100*d.sd,color=color,fmt='o-',linewidth=2.4,
                        markersize=6,capsize=3,label=label,zorder=3)


def save(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(folder/(name+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)


def main(require_complete=False):
    plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    pen,_,hashes,_=load_pen()
    rows=[dict(target='pen',method=r.method,budget=r.target_training_demos,seed=r.seed,success=r.late_success) for r in pen.itertuples()]
    manifest=json.loads((ROOT/'experiments/transfer_h1_all_v1/manifest.json').read_text())
    for j in [*[j for j in manifest['jobs'] if j['kind']=='ppo'],*manifest['reused_ppo']]:
        d=ROOT/j['out']
        if not (d/'DONE').exists():continue
        a=pd.read_csv(d/'train.csv');assert int(a.step.iloc[-1])==49938432
        rows.append(dict(target=j['target'],method=j['method'],budget=j['budget'],seed=j['seed'],success=float(a.eval_success.tail(3).mean())))
        hashes[str((d/'train.csv').relative_to(ROOT))]=hashlib.sha256((d/'train.csv').read_bytes()).hexdigest()
    raw=pd.DataFrame(rows)
    assert not raw.duplicated(['target','method','budget','seed']).any()
    summary=raw.groupby(['target','method','budget']).agg(mean=('success','mean'),sd=('success','std'),n=('seed','count')).reset_index()
    is_final=len(raw)==144 and len(summary)==48 and summary.n.eq(3).all()
    if require_complete:
        assert is_final, 'Final figure requires all 144 policies and 48 complete three-seed groups'
        assert set(raw.target)==set(TASKS)
        for _,data in summary.groupby('target'):
            assert len(data)==12 and set(data.budget)=={0,2,4,8,16,20}
    baselines={};baseline_rows=[]
    for task in TASKS:
        per_seed,stats=load_baseline(task);baselines[task]=stats;baseline_rows.extend(per_seed.to_dict('records'))
        hashes.update(stats['source_hashes'])
    fig,axes=plt.subplots(1,4,figsize=(18,4.5),layout='constrained',sharex=True,sharey=True)
    completed={}
    for ax,task in zip(axes.flat,TASKS):
        data=summary[summary.target==task];complete=int(data.n.eq(3).sum());completed[task]=complete
        curves(ax,data);draw_baseline(ax,baselines[task])
        style(ax,task.title()+('' if complete==12 else ' (running)'))
    # Stable legend even before VAE curves exist on the other tasks.
    axes.flat[0].legend(loc='lower right',frameon=False,fontsize=11)
    fig.suptitle('VAE transfer (H=1)',fontsize=21)
    fig.supxlabel('Target training demos');fig.supylabel('Success rate (%)')
    out=ROOT/'media/transfer_h1_all_v1';save(fig,out,'four_task_sr_vs_demos')
    out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(out/'four_task_per_seed.csv',index=False);summary.to_csv(out/'four_task_summary.csv',index=False)
    pd.DataFrame(baseline_rows).to_csv(out/'full_action_baselines.csv',index=False)
    (out/'four_task_manifest.json').write_text(json.dumps(dict(horizon=1,completed_triplets=completed,
        status='final' if is_final else 'in_progress',vae_policy_runs=len(raw),
        plotted_points='Only complete three-seed groups; ongoing trials are never extrapolated',
        metric='Last-three GPU evaluation SR per run; mean and sample SD across three seeds',
        baselines=baselines,layout='One horizontal row of four tasks',
        notes='All raw H1 baselines are Owen results, verified against origin/Owen 7530fbe: Pen week1 sigma=1, Relocate week3 sigma≈0.2, Door/Hammer week3_dh sigma=1. All baseline evaluation cadences are 5M. Door/Hammer references use Owen\'s mocap fixture implementation; transfer trials retain their frozen batched-model fixture implementation.',
        source_hashes=hashes),indent=2)+'\n')
    # The monitor's canonical summary image also carries all four baselines.
    import shutil
    if require_complete:
        for ext in ['png','pdf','svg']:
            shutil.copy2(out/('four_task_sr_vs_demos.'+ext),out/('four_task_sr_vs_demos_final.'+ext))
        shutil.copy2(out/'four_task_manifest.json',out/'four_task_final_manifest.json')
    dest=ROOT/'runs_gpu/transfer_h1_all_v1/summary/sr_vs_demos.png';dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(out/'four_task_sr_vs_demos.png',dest)
    chunks=pd.read_csv(ROOT/'runs_gpu/pen_chunk_transfer_v1/summary/rl_per_seed.csv')
    chunks=chunks[(chunks.horizon.isin([4,8]))&chunks.method.str.startswith('vae')]
    chunk_summary=chunks.groupby(['horizon','method','budget']).agg(mean=('late_success','mean'),sd=('late_success','std'),n=('seed','count')).reset_index()
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained',sharex=True,sharey=True)
    for ax,h in zip(axes,[4,8]):
        curves(ax,chunk_summary[chunk_summary.horizon==h]);draw_baseline(ax,baselines['pen'])
        style(ax,f'Pen (H={h})');ax.set_ylim(-3,116)
    axes[0].legend(loc='lower right',frameon=False,fontsize=10)
    fig.supxlabel('Pen training demos');fig.supylabel('Success rate (%)')
    save(fig,ROOT/'media/pen_chunk_transfer_v1','pen_chunk_sr_vs_demos')
    chunk_summary.to_csv(ROOT/'media/pen_chunk_transfer_v1/pen_chunk_sr_vs_demos_summary.csv',index=False)
    print('Complete three-seed VAE points per task:',completed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete',action='store_true')
    main(parser.parse_args().require_complete)
