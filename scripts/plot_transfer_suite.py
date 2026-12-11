"""Refresh transfer learning curves and adaptation traces from recorded metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
GROUP='transfer_suite_v1'


def main():
    out=ROOT/'runs_gpu'/GROUP/'summary';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'experiments'/GROUP/'manifest.json').read_text())
    rows=[]
    for j in manifest['jobs']:
        if j['kind']!='ppo' or j['study']!='hammer_transfer':continue
        p=ROOT/j['out']
        if not (p/'train.csv').exists():continue
        try:d=pd.read_csv(p/'train.csv').dropna(subset=['eval_success'])
        except (pd.errors.EmptyDataError,KeyError):continue
        if d.empty:continue
        initial=json.loads((p/'initial_eval.json').read_text())
        for r in [dict(step=0,**{k:v for k,v in initial.items() if k!='step'}),*d.to_dict('records')]:
            rows.append(dict(condition=j['condition'],seed=j['seed'],step=r['step'],success=r['eval_success'],ret=r['eval_return']))
    if rows:
        df=pd.DataFrame(rows);df.to_csv(out/'hammer_learning_curves.csv',index=False)
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for label,d in df.groupby('condition'):
            a=d.groupby('step').agg(mean_success=('success','mean'),sd_success=('success','std'),mean_return=('ret','mean'),sd_return=('ret','std')).reset_index()
            for ax,metric in zip(axes,['success','return']):
                x=a.step.to_numpy()/1e6;y=a['mean_'+metric].to_numpy();s=a['sd_'+metric].fillna(0).to_numpy()
                line,=ax.plot(x,y,label=label.replace('src_','').replace('_','+'))
                ax.fill_between(x,y-s,y+s,alpha=.12,color=line.get_color());ax.set(xlabel='Environment steps (millions)',ylabel=metric);ax.grid(alpha=.2)
        axes[0].set_ylim(-.05,1.05);axes[1].legend(fontsize=8)
        fig.suptitle('Hammer transfer: frozen shared-hand VAEs + two direct arm actions; mean ± seed SD')
        fig.savefig(out/'hammer_transfer_learning_curves.png',dpi=160);plt.close(fig)
    path=out/'supervised_learning.csv'
    try:traces=pd.read_csv(path)
    except (FileNotFoundError,pd.errors.EmptyDataError):return
    if traces.empty:return
    for kind in ['vae','bc']:
        fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained')
        for i,target in enumerate(['pen','hammer']):
            for k,budget in enumerate([2,4,8,16,20]):
                ax=axes[i,k]
                for method in [kind+'_scratch',kind+'_pretrained']:
                    d=traces[(traces.target==target)&(traces.budget==budget)&(traces.method==method)]
                    if d.empty:continue
                    a=d.groupby('update').heldout_mse.agg(['mean','std']).reset_index()
                    x=a['update'].to_numpy();y=a['mean'].to_numpy();sd=a['std'].fillna(0).to_numpy()
                    line,=ax.plot(x,y,marker='.',label=method.replace(kind+'_',''))
                    ax.fill_between(x,np.maximum(0,y-sd),y+sd,color=line.get_color(),alpha=.15)
                ax.set(title=f'{target}, {budget} demos',xlabel='Supervised updates',ylabel='Held-out MSE',xscale='symlog');ax.set_xscale('symlog',linthresh=100);ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=8)
        fig.suptitle(('24-hand-action VAE reconstruction' if kind=='vae' else 'Native-action BC prediction')+'; fixed final checkpoint; target test never selects models')
        fig.savefig(out/f'{kind}_adaptation_learning.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
