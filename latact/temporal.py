"""Door/Hammer temporal controls: per-step actions, repeat, learned chunks, direct chunks.

Every VAE covers the task's entire native action vector. Native direct chunks
are identity representations with H times as many policy outputs. No policy BC
is used. All comparisons match physical environment steps, not decision counts.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import pickle
import shlex
import subprocess
import sys

import numpy as np

from latact.transfer import ROOT, sha, write_json

PLAN=Path('experiments/temporal_v1')
GROUP='temporal_v1'
DEFAULTS=dict(group=GROUP,tasks=['door','hammer'],seeds=[0,1,2],latents=[8,16],conds=['none','std'],chunks=[4,8],
    total_steps=50000000,num_envs=4096,physical_unroll=32,epochs=4,minibatches=32,lr=.0003,
    hidden='512,256,128',gamma=.99,lam=.95,clip=.2,ent_coef=0.,eval_every=5000000,eval_envs=256,
    vae_steps=20000,vae_beta=.001,vae_hidden=256,vae_layers=3,representation_seed=0,split_seed=0,val_episodes=5,
    full_sigmas=[.2,math.exp(-1)],pca_sigmas=[1.,1.6],vae_sigma=1.,repeat=4,
    policy_bc=False,obs_mode='std',all_native_actuators=True,cpu_eval_episodes=50,cpu_eval_seed=50000,
    primary_comparison='CPU evaluation of best GPU checkpoint, as in Owen week 3; final and late GPU metrics reported separately',
    chunk_loss='sum reconstruction error across H times native action dimension; beta unchanged, matching Owen')


def read(plan=PLAN,root=ROOT):
    return json.loads((Path(root)/plan/'config.json').read_text()),json.loads((Path(root)/plan/'manifest.json').read_text())


def prepare(plan=PLAN,root=ROOT,cfg=None):
    from latact.action_reps import FullChunkRep,load_rep,save_rep
    from latact.envs import ACT_DIM
    root,plan=Path(root),Path(plan);cfg=dict(DEFAULTS if cfg is None else cfg)
    write_json(root/plan/'config.json',cfg,immutable=True)
    hashes={t:sha(root/'data'/f'{t}_human.npz') for t in cfg['tasks']}
    jobs=[];registry={};reused={}
    def add(kind,ident,out,deps=(),**details):
        job=dict(id=ident,kind=kind,out=str(out),dependencies=list(deps),**details)
        job['command']=shlex.join(['python','-m','latact.temporal','ppo' if kind=='ppo' else 'fit','--plan',str(plan),'--job',ident,'--out',str(out)])
        jobs.append(job);return job
    for task in cfg['tasks']:
        for dim,cond,H in itertools.product(cfg['latents'],cfg['conds'],[1,*cfg['chunks']]):
            key=(task,dim,cond,H)
            if dim==8 and H==1:
                path=Path('reps')/task/'extension_v1'/f'vae_{cond}_z8_b0.001.pt'
                rep=load_rep(root/path,ACT_DIM[task]);assert (rep.dim,rep.chunk,rep.cond_mode)==(8,1,cond)
                assert rep.vae.enc[0].out_features==256
                assert rep.meta.get('split_seed')==0 and rep.meta.get('val_episodes')==5
                registry[key]=dict(path=str(path),sha256=sha(root/path),dependencies=[])
                reused[str(path)]=sha(root/path)
            else:
                ident=f'{task}_vae{dim}{cond}_H{H}'
                out=Path('reps')/cfg['group']/task/f'vae{dim}{cond}_H{H}'
                job=add('source_vae',ident,out,task=task,zdim=dim,cond=cond,horizon=H,dataset=f'data/{task}_human.npz',dataset_sha256=hashes[task])
                registry[key]=dict(path=str(out/'vae.pt'),dependencies=[job['id']])
        path=Path('reps')/task/'extension_v1/pca_k8.pt'
        rep=load_rep(root/path,ACT_DIM[task]);assert rep.dim==8 and rep.chunk==1
        reused[str(path)]=sha(root/path)
        for H in cfg['chunks']:
            dest=Path('reps')/cfg['group']/task/f'full_chunk_H{H}.pt'
            (root/dest).parent.mkdir(parents=True,exist_ok=True)
            if (root/dest).exists():
                rep=load_rep(root/dest,ACT_DIM[task]);assert rep.kind=='full_chunk' and rep.chunk==H
            else:save_rep(FullChunkRep(ACT_DIM[task],H),root/dest,task=task,trained=False,identity_native_sequence=True)
    def condition(task,seed,family,mode,H,sigma,rep,zdim=None,cond='none',deps=(),rep_sha=None):
        if family=='full':label=f'full_sig{sigma:.2g}_{mode}{H if H>1 else ""}'
        elif family=='pca8':label=f'pca8_sig{sigma:g}_{mode}{H if H>1 else ""}'
        else:label=f'vae{zdim}{cond}_{mode}{H if H>1 else ""}'
        out=f'runs_gpu/{cfg["group"]}/ppo/{task}/{label}/std/s{seed}'
        add('ppo',f'{task}_{label}_s{seed}',out,deps,task=task,seed=seed,condition=label,family=family,mode=mode,
            horizon=H,sigma=sigma,representation=rep,representation_sha256=rep_sha,zdim=zdim,cond=cond,
            physical_batch=cfg['num_envs']*cfg['physical_unroll'],decision_batch=cfg['num_envs']*(cfg['physical_unroll']//H))
    # Start known successful native exploration controls before the other conditions.
    for seed,task in itertools.product(cfg['seeds'],cfg['tasks']):
        for sigma in reversed(cfg['full_sigmas']):
            condition(task,seed,'full','step',1,sigma,'full')
            condition(task,seed,'full','repeat',4,sigma,'full')
            for H in cfg['chunks']:
                rep=f'reps/{cfg["group"]}/{task}/full_chunk_H{H}.pt'
                condition(task,seed,'full','direct',H,sigma,rep,rep_sha=sha(root/rep))
        for sigma in cfg['pca_sigmas']:
            rep=f'reps/{task}/extension_v1/pca_k8.pt'
            for mode,H in [('step',1),('repeat',4)]:condition(task,seed,'pca8',mode,H,sigma,rep,rep_sha=reused[rep])
        for dim,cond in itertools.product(cfg['latents'],cfg['conds']):
            for mode,H in [('step',1),('chunk',4),('chunk',8)]+([('repeat',4)] if dim==8 else []):
                entry=registry[task,dim,cond,1 if mode=='repeat' else H]
                condition(task,seed,'vae','repeat' if mode=='repeat' else mode,H,cfg['vae_sigma'],entry['path'],dim,cond,
                          entry['dependencies'],entry.get('sha256'))
    from collections import Counter
    counts=dict(Counter(j['kind'] for j in jobs));assert counts==dict(source_vae=20,ppo=156),counts
    assert len({j['out'] for j in jobs})==176
    owners={j['id']:'local' if j['family']=='full' and abs(j['sigma']-math.exp(-1))<1e-8 else 'fir' for j in jobs if j['kind']=='ppo'}
    assert list(owners.values()).count('local')==24 and list(owners.values()).count('fir')==132
    manifest=dict(group=cfg['group'],counts=counts,total_training_jobs=len(jobs),jobs=jobs,original_demo_sha256=hashes,reused_checkpoints=reused,
                  owen_reference='scripts/make_week3_jobs.py: C (learned chunks) and F (repeat control)',
                  additions=['Direct full-action H4/H8 identity sequence control','Matched full sigma 0.2 vs exp(-1); PCA sigma 1 vs 1.6','Fresh H1 controls with the same current PPO implementation'])
    write_json(root/plan/'manifest.json',manifest,immutable=True)
    write_json(root/plan/'ownership.json',dict(revision=1,jobs=owners,local_ppo=24,fir_ppo=132),immutable=True)
    for mode in ['supervised','ppo']:
        text='\n'.join(j['command'] for j in jobs if (j['kind']=='ppo')==(mode=='ppo'))+'\n'
        path=root/plan/(mode+'.txt');assert not path.exists() or path.read_text()==text;path.write_text(text)
    print(json.dumps(dict(counts=counts,local_ppo=24,fir_ppo=132,reused_representations=len(reused)),indent=2))
    return manifest


def selected(plan,ident,out=None):
    cfg,m=read(plan);job=next(j for j in m['jobs'] if j['id']==ident)
    if out is not None:assert out==job['out'],(out,job['out'])
    byid={j['id']:j for j in m['jobs']}
    for dep in job['dependencies']:assert (ROOT/byid[dep]['out']/'DONE').exists(),dep
    return cfg,m,job


def fit(plan,ident,out):
    import torch
    from latact.action_reps import save_rep
    from latact.demos import load_demos
    from latact.train_reps import train_vae,chunkify,evaluate
    cfg,m,j=selected(plan,ident,out);assert sha(ROOT/j['dataset'])==j['dataset_sha256']
    torch.set_num_threads(1)
    data=load_demos(ROOT/j['dataset'],j['cond'],val_episodes=cfg['val_episodes'],seed=cfg['split_seed'])
    tr,va=(chunkify(data[k],j['horizon']) for k in ['train','val'])
    assert set(tr['episode']).isdisjoint(va['episode'])
    d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
    write_json(d/'args.json',dict(config=cfg,job=j,train_episodes=np.unique(tr['episode']).tolist(),val_episodes=np.unique(va['episode']).tolist()))
    rep,extra=train_vae(tr,va,j['zdim'],cfg['vae_beta'],j['cond'],cfg['vae_steps'],'cpu',seed=cfg['representation_seed'],
                         hidden=cfg['vae_hidden'],layers=cfg['vae_layers'],chunk=j['horizon'])
    assert rep.act_dim=={'door':28,'hammer':26}[j['task']]
    assert all(torch.isfinite(x).all() for x in rep.state_dict().values())
    torch.manual_seed(12345);metrics=evaluate(rep,va['a'],va['cond'],n_prior=64)
    save_rep(rep,d/'vae.pt',**metrics,**extra,task=j['task'],dataset_sha256=j['dataset_sha256'],
             split_seed=cfg['split_seed'],val_episodes=cfg['val_episodes'],seed=cfg['representation_seed'],
             all_native_actuators=True)
    write_json(d/'metrics.json',dict(**extra,**metrics,prior_samples=64,updates=cfg['vae_steps'],chunk=j['horizon'],zdim=j['zdim'],cond=j['cond']))


def ppo(plan,ident,out,smoke=False):
    import torch
    from latact.action_reps import load_rep
    from latact.envs import ACT_DIM
    from latact.validate_mjx import source_hashes
    cfg,m,j=selected(plan,ident,None if smoke else out)
    if smoke:assert out.startswith(f'runs_gpu/{cfg["group"]}/smoke/')
    v=json.loads((ROOT/'runs_gpu'/cfg['group']/'validation'/f'{j["task"]}.json').read_text())
    assert v['checks_passed'] and v['source_hashes']==source_hashes()
    rep=load_rep(ROOT/j['representation'] if j['representation']!='full' else 'full',ACT_DIM[j['task']])
    assert rep.cond_mode==j['cond'] and rep.chunk==(1 if j['mode']=='repeat' else j['horizon'])
    if j['representation_sha256']:assert sha(ROOT/j['representation'])==j['representation_sha256']
    assert j['horizon'] in (1,4,8) and cfg['physical_unroll']%j['horizon']==0
    unroll=cfg['physical_unroll']//j['horizon']
    args=[sys.executable,'-m','latact.ppo_jax','--task',j['task'],'--obs_mode','std','--rep',j['representation'],'--seed',str(j['seed']),
          '--total_steps',str(4096 if smoke else cfg['total_steps']),'--num_envs',str(64 if smoke else cfg['num_envs']),
          '--unroll',str(unroll),'--epochs',str(1 if smoke else cfg['epochs']),'--minibatches',str(4 if smoke else cfg['minibatches']),
          '--lr',str(cfg['lr']),'--hidden',cfg['hidden'],'--gamma',str(cfg['gamma']),'--lam',str(cfg['lam']),
          '--clip',str(cfg['clip']),'--ent_coef',str(cfg['ent_coef']),'--init_logstd',str(math.log(j['sigma'])),
          '--eval_every',str(cfg['eval_every']),'--eval_envs',str(8 if smoke else cfg['eval_envs']),'--eval_initial','--out',out]
    if j['mode']=='repeat':args+=['--repeat',str(j['horizon'])]
    d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
    write_json(d/'launch.json',dict(job=j,command=args,representation_sha256=sha(ROOT/j['representation']) if j['representation']!='full' else None))
    subprocess.run(args,cwd=ROOT,check=True)
    # Best-checkpoint CPU evaluation matches Owen's primary reporting protocol.
    torch.set_num_threads(1)
    from latact.viz import eval_cpu
    result=eval_cpu(str(d/'best.pkl'),n=2 if smoke else cfg['cpu_eval_episodes'],seed=cfg['cpu_eval_seed'])
    assert all(np.isfinite(value) for value in result.values())
    write_json(d/'cpu_eval.json',dict(**result,episodes=2 if smoke else cfg['cpu_eval_episodes'],seed=cfg['cpu_eval_seed'],checkpoint='best.pkl'))


def summarize(plan=PLAN):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,m=read(plan);rows=[];curves=[];fits=[]
    root=ROOT/'runs_gpu'/cfg['group'];out=root/'summary';out.mkdir(parents=True,exist_ok=True)
    for j in m['jobs']:
        d=ROOT/j['out']
        if j['kind']!='ppo':
            if (d/'metrics.json').exists():fits.append({**json.loads((d/'metrics.json').read_text()),'task':j['task'],'zdim':j['zdim'],'cond':j['cond'],'horizon':j['horizon'],'complete':(d/'DONE').exists()})
            continue
        if not (d/'train.csv').exists():continue
        try:df=pd.read_csv(d/'train.csv').dropna(subset=['eval_success'])
        except (pd.errors.EmptyDataError,KeyError):continue
        if df.empty:continue
        initial=json.loads((d/'initial_eval.json').read_text());x=np.r_[0,df.step.to_numpy()];y=np.r_[initial['eval_success'],df.eval_success.to_numpy()]
        cpu=json.loads((d/'cpu_eval.json').read_text()) if (d/'cpu_eval.json').exists() else {}
        rows.append(dict(**{k:j[k] for k in ['task','condition','family','mode','horizon','sigma','zdim','cond','seed']},complete=(d/'DONE').exists(),
                    step=int(df.step.iloc[-1]),late_success=float(df.eval_success.tail(3).mean()),final_success=float(df.eval_success.iloc[-1]),
                    initial_success=initial['eval_success'],success_auc=float(np.trapezoid(y,x)/x[-1]),final_return=float(df.eval_return.iloc[-1]),
                    cpu_success=cpu.get('cpu_success',np.nan),cpu_return=cpu.get('cpu_return',np.nan)))
        curves.extend(dict(task=j['task'],condition=j['condition'],seed=j['seed'],step=r['step'],success=r['eval_success']) for r in df.to_dict('records'))
    pd.DataFrame(fits).to_csv(out/'representation_metrics.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'evaluations.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(out/'per_seed.csv',index=False)
    if not df.empty:
        complete=df[df.complete]
        if not complete.empty:
            complete.groupby(['task','condition','family','mode','horizon','sigma'],dropna=False).agg(n=('seed','count'),
              mean_cpu_success=('cpu_success','mean'),sd_cpu_success=('cpu_success','std'),mean_late_success=('late_success','mean'),sd_late_success=('late_success','std'),
              mean_auc=('success_auc','mean'),sd_auc=('success_auc','std')).to_csv(out/'summary.csv')
            fig,axes=plt.subplots(2,1,figsize=(15,10),layout='constrained')
            for ax,task in zip(axes,cfg['tasks']):
                a=complete[complete.task==task].groupby('condition').cpu_success.agg(['mean','std'])
                ax.bar(range(len(a)),a['mean'],yerr=a['std'].fillna(0),capsize=2)
                ax.set_xticks(range(len(a)),a.index,rotation=65,ha='right',fontsize=7)
                ax.set(title=f'{task}: best-checkpoint CPU success (50 episodes)',ylabel='Success',ylim=(0,1.12));ax.grid(axis='y',alpha=.2)
            fig.savefig(out/'cpu_summary.png',dpi=160);plt.close(fig)
        c=pd.DataFrame(curves)
        for task in cfg['tasks']:
            fig,axes=plt.subplots(2,3,figsize=(17,9),layout='constrained')
            for ax,group in zip(axes.flat,['full_sig0.37','full_sig0.2','pca8','vae8none','vae8std','vae16']):
                for condition,d in c[(c.task==task)&c.condition.str.startswith(group)].groupby('condition'):
                    a=d.groupby('step').success.agg(['mean','std']).reset_index();x=a.step.to_numpy()/1e6;y=a['mean'].to_numpy();sd=a['std'].fillna(0).to_numpy()
                    line,=ax.plot(x,y,label=condition);ax.fill_between(x,y-sd,y+sd,alpha=.12,color=line.get_color())
                ax.set(title=group,xlabel='Environment steps (millions)',ylabel='GPU success',ylim=(-.04,1.04));ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=7)
            fig.suptitle(f'{task.title()} temporal action controls: mean ± seed SD')
            fig.savefig(out/f'{task}_learning_curves.png',dpi=160);plt.close(fig)
    counts={k:dict(planned=sum(j['kind']==k for j in m['jobs']),done=sum((ROOT/j['out']/'DONE').exists() for j in m['jobs'] if j['kind']==k)) for k in ['source_vae','ppo']}
    write_json(out/'progress.json',counts)


def finalize(plan=PLAN):
    import torch
    from latact.action_reps import load_rep
    cfg,m=read(plan);hashes={};model_count=0
    for task,digest in m['original_demo_sha256'].items():assert sha(ROOT/'data'/f'{task}_human.npz')==digest
    for j in m['jobs']:
        d=ROOT/j['out'];assert (d/'DONE').exists(),j['id'];assert not (d/'FAILED').exists(),j['id']
        (d/'CLAIM').unlink(missing_ok=True)
        if j['kind']=='ppo':
            args=json.loads((d/'args.json').read_text());rows=list(csv.DictReader((d/'train.csv').open()))
            assert int(rows[-1]['step'])==49938432
            assert args['num_envs']*args['unroll']*j['horizon']==131072
            assert args['task']==j['task'] and args['seed']==j['seed'] and args['rep']==j['representation']
            assert args['bc_demos'] is None and args['bc_checkpoint'] is None and args['actor_checkpoint'] is None
            np.testing.assert_allclose(np.exp(args['init_logstd']),j['sigma'])
            assert args['repeat']==(j['horizon'] if j['mode']=='repeat' else 1)
            cpu=json.loads((d/'cpu_eval.json').read_text());assert cpu['episodes']==50 and cpu['seed']==50000
            for name in ['best.pkl','last.pkl']:
                ck=pickle.load((d/name).open('rb'))
                leaves=[]
                def visit(x):
                    if isinstance(x,dict):
                        for v in x.values():visit(v)
                    elif isinstance(x,(list,tuple)):
                        for v in x:visit(v)
                    else:leaves.append(x)
                visit(ck['params']);visit(ck['obs_rms']);assert all(np.isfinite(x).all() for x in leaves)
                hashes[str((d/name).relative_to(ROOT))]=sha(d/name);model_count+=1
            for name in ['args.json','train.csv','cpu_eval.json']:hashes[str((d/name).relative_to(ROOT))]=sha(d/name)
        else:
            rep=load_rep(d/'vae.pt');assert rep.chunk==j['horizon'] and rep.dim==j['zdim']
            assert all(torch.isfinite(x).all() for x in rep.state_dict().values());model_count+=1
            hashes[str((d/'vae.pt').relative_to(ROOT))]=sha(d/'vae.pt')
    out=ROOT/'runs_gpu'/cfg['group']/'summary'
    write_json(out/'artifact_sha256.json',hashes)
    write_json(out/'validation.json',dict(all_done=True,ppo=156,vae_fits=20,trained_model_files_finite=model_count,
                                        cpu_eval_episodes=50,ppo_final_steps=49938432,matched_physical_batch=131072,no_policy_bc=True))
    print(f'All 176 jobs complete; {model_count} trained model files finite')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','fit','ppo','summarize','finalize']);p.add_argument('--plan',type=Path,default=PLAN)
    p.add_argument('--job');p.add_argument('--out');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare(a.plan)
    elif a.action=='summarize':summarize(a.plan)
    elif a.action=='finalize':finalize(a.plan)
    elif a.action=='fit':fit(a.plan,a.job,a.out)
    else:ppo(a.plan,a.job,a.out,a.smoke)


if __name__=='__main__':main()
