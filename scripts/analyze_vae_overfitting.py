"""Diagnose reconstruction overfitting from saved traces; never select new checkpoints."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'runs_gpu/transfer_suite_v1/summary/supervised_learning.csv'
    d=pd.read_csv(source);d=d[d.method.str.startswith('vae')]
    out=ROOT/'media/transfer_suite_v1';out.mkdir(parents=True,exist_ok=True)
    rows=[];per_seed=[]
    for (target,method,budget),g in d.groupby(['target','method','budget']):
        a=g.groupby('update')[['train_mse','heldout_mse']].mean();best=int(a.heldout_mse.idxmin())
        rows.append(dict(target=target,method=method,demos=int(budget),best_logged_mean_update=best,
                         best_logged_mean_heldout_mse=a.loc[best,'heldout_mse'],final_heldout_mse=a.iloc[-1].heldout_mse,
                         final_over_best=a.iloc[-1].heldout_mse/a.loc[best,'heldout_mse'],
                         heldout_mse_at_1000=a.loc[1000,'heldout_mse'],train_mse_at_1000=a.loc[1000,'train_mse'],
                         final_train_mse=a.iloc[-1].train_mse))
        for seed,s in g.groupby('seed'):
            s=s.sort_values('update');b=s.loc[s.heldout_mse.idxmin()]
            per_seed.append(dict(target=target,method=method,demos=int(budget),seed=int(seed),
                                 best_logged_update=int(b['update']),best_heldout_mse=b.heldout_mse,
                                 final_heldout_mse=s.iloc[-1].heldout_mse,final_train_mse=s.iloc[-1].train_mse))
    table=pd.DataFrame(rows);table.to_csv(out/'vae_overfitting_summary.csv',index=False)
    trials=pd.DataFrame(per_seed);trials.to_csv(out/'vae_overfitting_per_seed.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for target in ['pen','hammer']:
        fig,axes=plt.subplots(2,5,figsize=(17,7.5),layout='constrained',sharex=True)
        for col,budget in enumerate([2,4,8,16,20]):
            for method,color,label in [('vae_scratch','#2563eb','From scratch'),('vae_pretrained','#ea580c','Pretrained → adapted')]:
                g=d[(d.target==target)&(d.method==method)&(d.budget==budget)&(d['update']>0)]
                a=g.groupby('update')[['train_mse','heldout_mse']].agg(['mean','std'])
                x=a.index.to_numpy()
                for row,metric in [(0,'heldout_mse'),(1,'train_mse')]:
                    ax=axes[row,col];y=a[(metric,'mean')].to_numpy();sd=a[(metric,'std')].to_numpy()
                    ax.plot(x,y,color=color,label=label,marker='o',markersize=3,linewidth=1.7)
                    ax.fill_between(x,np.maximum(y-sd,1e-9),y+sd,color=color,alpha=.13)
                    ax.set_xscale('log');ax.set_xticks([100,1000,20000],['100','1k','20k']);ax.grid(alpha=.2)
                    if row==0:ax.set_ylim(bottom=0);ax.set_title(f'{budget} target demos')
                    else:ax.set_yscale('log');ax.set_xlabel('Supervised updates')
            axes[0,col].set_ylabel('Held-out action MSE');axes[1,col].set_ylabel('Training action MSE (log)')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
        fig.suptitle(f'{target.title()}: held-out reconstruction rises after early improvement while training error falls\nMean ± sample SD, 3 paired trials; step 0 omitted to show fine-tuning behavior',fontsize=13)
        for ext in ['png','pdf']:fig.savefig(out/f'{target}_vae_overfitting.{ext}',dpi=180)
        plt.close(fig)
    result=dict(trials=len(trials),trials_with_final_mse_above_best_logged=int((trials.final_heldout_mse>trials.best_heldout_mse).sum()),
                diagnostic_only=True,checkpoint_selection_unchanged='All reported PPO runs used the predefined final 20000-update checkpoint',
                interpretation='Best logged test errors are retrospective diagnostics, not unbiased validation-selected model results')
    (out/'vae_overfitting_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    print(table[(table.target=='pen')&(table.method=='vae_pretrained')].to_string(index=False))
    print('Fixed 1000-update comparison:')
    print(table.pivot(index=['target','demos'],columns='method',values='heldout_mse_at_1000').to_string())


if __name__=='__main__':main()
