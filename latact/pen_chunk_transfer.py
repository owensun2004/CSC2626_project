"""Pen H4/H8 few-demo VAE transfer; H1 and BC controls are reused.

Unconditional shared-24-action VAEs, source tasks Relocate/Door/Hammer,
the same target episode subsets and validation-selection trainer as H1.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np

from latact.transfer import ROOT, TASKS, sha, write_arrays, write_json
from latact.transfer_suite import read_plan, job_for

GROUP='pen_chunk_transfer_v1'
PLAN=Path('experiments')/GROUP


def shared_chunks(actions, episodes, indices, horizon, rows=None):
    """Select canonical actuators, then form within-episode temporal windows.

    Input must contain complete contiguous episode fragments. Sample source
    centers only AFTER this operation, never chunk shuffled sampled actions.
    """
    from latact.train_reps import chunkify
    if horizon not in (4,8):raise ValueError('Expected H=4 or H=8')
    if len(actions)!=len(episodes):raise ValueError('Action/episode lengths differ')
    for ep in np.unique(episodes):
        positions=np.flatnonzero(episodes==ep)
        if not np.array_equal(positions,np.arange(positions[0],positions[-1]+1)):
            raise ValueError('Episode rows are interleaved')
        if rows is not None and np.any(np.diff(rows[positions])!=1):
            raise ValueError('Chunking requires consecutive frames inside each episode')
    a=np.asarray(actions[:,indices],dtype=np.float32)
    if a.shape[1]!=24:raise ValueError('Expected the canonical 24 actuators')
    return chunkify(dict(a=a,episode=episodes,cond=np.empty((len(a),0),np.float32)),horizon)['a']


def command(action,ident,out):
    return shlex.join(['python','-m','latact.pen_chunk_transfer',action,'--job',ident,'--out',out])


def prepare():
    from latact.validate_mjx import source_hashes
    oldcfg,old=read_plan(Path('experiments/pen_vae_selection_v1'))
    cfg=dict(oldcfg,group=GROUP,horizons=[4,8],physical_unroll=32,
        conditioning='none',source_tasks=['relocate','door','hammer'],
        source_pool='Same balanced 4000 train / 1000 validation window centers as H1, expanded before sampling',
        chunk_loss='Sum reconstruction error over H*24 scalars plus unchanged beta*KL, matching Owen',
        padding='Repeat last action within each episode; no cross-episode or cross-task windows',
        reuse_h1_plan='experiments/pen_vae_selection_v1',
        comparison='H1 validation-selected VAE/PPO and the existing 30 Pen BC policies; no control retraining')
    base=ROOT/PLAN;write_json(base/'config.json',cfg,immutable=True)
    mapping=json.loads((ROOT/'experiments/transfer_pen_v1/actuator_mapping.json').read_text())
    write_json(base/'actuator_mapping.json',mapping,immutable=True)
    spec=json.loads((ROOT/'experiments/transfer_pen_v1/specs/src_relocate_door_hammer.json').read_text())
    assert spec['sources']==cfg['source_tasks'] and sha(ROOT/spec['dataset'])==spec['dataset_sha256']
    with np.load(ROOT/spec['dataset']) as d:pool={k:d[k] for k in d.files}
    jobs=[]
    def add(kind,ident,out,dependencies=(),**details):
        j=dict(id=ident,kind=kind,out=out,dependencies=list(dependencies),**details)
        j['command']=command('ppo' if kind=='ppo' else 'fit',ident,out);jobs.append(j);return j
    for h in cfg['horizons']:
        arrays={}
        for split in ['train','val']:
            ids=pool[split+'_provenance'];actions=np.empty((len(ids),h*24),np.float32)
            assert not np.isin(ids[:,0],TASKS.index('pen')).any()
            for task in cfg['source_tasks']:
                assert sha(ROOT/f'data/{task}_human.npz')==old['original_demo_sha256'][task]
                at=np.flatnonzero(ids[:,0]==TASKS.index(task));center=ids[at,1]
                with np.load(ROOT/f'data/{task}_human.npz') as d:
                    assert np.array_equal(d['episode'][center],ids[at,2])
                    assert set(ids[at,2]).issubset(spec['train' if split=='train' else 'validation'][task]['available_episodes'])
                    idx=mapping['tasks'][task]['indices']
                    np.testing.assert_array_equal(d['actions'][center][:,idx],pool[split+'_actions'][at])
                    chunks=shared_chunks(d['actions'],d['episode'],idx,h)
                    actions[at]=chunks[center]
            arrays[split+'_actions']=actions;arrays[split+'_provenance']=ids
        for task in cfg['source_tasks']:
            tid=TASKS.index(task)
            assert set(arrays['train_provenance'][arrays['train_provenance'][:,0]==tid,2]).isdisjoint(
                arrays['val_provenance'][arrays['val_provenance'][:,0]==tid,2])
        dataset=f'data/{GROUP}/source_H{h}.npz';write_arrays(ROOT/dataset,**arrays)
        add('source_vae',f'source_H{h}',f'reps/{GROUP}/sources/vae8none_H{h}',horizon=h,seed=0,
            source_tasks=cfg['source_tasks'],dataset=dataset,dataset_sha256=sha(ROOT/dataset))
    for previous in old['jobs']:
        if previous['kind']!='adapt_vae':continue
        assert previous['target']=='pen'
        for h in cfg['horizons']:
            method,budget,seed=(previous[k] for k in ['method','budget','seed'])
            ident=f'pen_{method}_H{h}_n{budget}_s{seed}'
            out=f'reps/{GROUP}/adaptation/pen/{method}/H{h}/n{budget}/s{seed}'
            pretrained=method=='vae_pretrained'
            add('adapt_vae',ident,out,[f'source_H{h}'] if pretrained else [],horizon=h,target='pen',
                method=method,budget=budget,seed=seed,episodes=previous['episodes'],
                validation_episodes=previous['validation_episodes'],dataset=previous['dataset'],
                dataset_sha256=previous['dataset_sha256'],validation_dataset=previous['validation_dataset'],
                validation_sha256=previous['validation_sha256'],source_tasks=cfg['source_tasks'] if pretrained else [],
                initialization=f'reps/{GROUP}/sources/vae8none_H{h}/vae.pt' if pretrained else None,
                h1_reference=previous['out'])
            pout=f'runs_gpu/{GROUP}/demo_efficiency/pen/{method}_H{h}_n{budget}/std/s{seed}'
            add('ppo','ppo_'+ident,pout,[ident],horizon=h,target='pen',method=method,condition=method,
                budget=budget,seed=seed,representation=out+'/vae.pt',physical_batch=131072,
                decision_batch=131072//h,actor_checkpoint=None)
    from collections import Counter
    counts=dict(Counter(j['kind'] for j in jobs));assert counts==dict(source_vae=2,adapt_vae=60,ppo=60)
    assert len({j['out'] for j in jobs})==122
    manifest=dict(group=GROUP,counts=counts,total_training_jobs=122,jobs=jobs,
        original_demo_sha256=old['original_demo_sha256'],reused_h1_plan=cfg['reuse_h1_plan'],reused_bc=old['reused_bc'],
        source_center_provenance=dict(dataset=spec['dataset'],sha256=spec['dataset_sha256']))
    write_json(base/'manifest.json',manifest,immutable=True)
    owners={j['id']:('local' if j['seed']==0 else 'fir') for j in jobs if j['kind']=='ppo'}
    write_json(base/'ownership.json',dict(jobs=owners),immutable=True)
    for name,ppo in [('supervised',False),('ppo',True)]:
        text='\n'.join(j['command'] for j in jobs if (j['kind']=='ppo')==ppo)+'\n'
        p=base/(name+'.txt');assert not p.exists() or p.read_text()==text;p.write_text(text)
    report=ROOT/'runs_gpu/transfer_pen_v1/validation/pen.json';v=json.loads(report.read_text())
    assert v['checks_passed'] and v['source_hashes']==source_hashes()
    dst=ROOT/'runs_gpu'/GROUP/'validation/pen.json';dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(report,dst)
    files=['latact/pen_chunk_transfer.py','latact/train_reps.py','latact/ppo_jax.py','latact/action_reps.py',
           'latact/mjx_env.py','latact/envs.py','latact/demos.py','scripts/run_transfer_suite.py']
    write_json(base/'source_hashes.json',{p:sha(ROOT/p) for p in files},immutable=True)
    print(json.dumps(dict(counts=counts,local_ppo=20,fir_ppo=40,reused_h1_vae=30,reused_h1_ppo=30,reused_bc=30)))


def fit(ident,out):
    import torch
    from latact.action_reps import load_rep,save_rep
    from latact.train_reps import train_vae,evaluate
    cfg,manifest,j=job_for(PLAN,ident,out);h=j['horizon']
    assert sha(ROOT/j['dataset'])==j['dataset_sha256']
    source=j['kind']=='source_vae';splits=[]
    if source:
        assert 'pen' not in j['source_tasks']
        with np.load(ROOT/j['dataset']) as d:
            for key in ['train_actions','val_actions']:
                a=d[key];splits.append(dict(a=a,cond=np.empty((len(a),0),np.float32)))
    else:
        assert set(j['episodes']).isdisjoint(j['validation_episodes']) and len(j['episodes'])==j['budget']
        for key,checksum,eps in [('dataset','dataset_sha256','episodes'),
                                 ('validation_dataset','validation_sha256','validation_episodes')]:
            assert sha(ROOT/j[key])==j[checksum]
            with np.load(ROOT/j[key]) as d:
                assert set(np.unique(d['episode']))==set(j[eps])
                a=shared_chunks(d['shared_actions'],d['episode'],list(range(24)),h,rows=d['row'])
                splits.append(dict(a=a,cond=np.empty((len(a),0),np.float32)))
    initial=None
    if j.get('initialization'):
        r=load_rep(ROOT/j['initialization'])
        assert (r.dim,r.act_dim,r.chunk,r.cond_mode)==(8,24,h,'none')
        assert set(r.meta['source_tasks'])=={'relocate','door','hammer'}
        initial=r.vae
    torch.set_num_threads(1);directory=ROOT/out;directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/'args.json',dict(config=cfg,job=j,
        initialization_sha256=sha(ROOT/j['initialization']) if initial is not None else None))
    trace=[]
    def record(row):
        trace.append(row);write_json(directory/'learning.json',trace);print(json.dumps(row),flush=True)
    rep,extra=train_vae(*splits,cfg['latent_dim'],cfg['beta'],'none',cfg['source_vae_steps'] if source else cfg['adaptation_steps'],
        'cpu',seed=j['seed'],hidden=cfg['hidden'],layers=cfg['layers'],bs=cfg['batch_size'],lr=cfg['lr'],chunk=h,
        initial_vae=initial,trace_callback=record)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    torch.manual_seed(12345);score=evaluate(rep,splits[1]['a'],splits[1]['cond'],n_prior=256)
    with torch.no_grad():
        val=torch.as_tensor(splits[1]['a']);c=torch.as_tensor(splits[1]['cond'])
        reconstructed=rep.decode(rep.encode(val,c),c)
        first_action_mse=float((reconstructed[:,:24]-val[:,:24]).square().mean())
    save_rep(rep,directory/'vae.pt',**extra,**score,source_tasks=j['source_tasks'],
        adapted_target=None if source else 'pen',budget=j.get('budget'),seed=j['seed'],
        train_episodes=j.get('episodes'),validation_episodes=j.get('validation_episodes'),
        validation_role='source_validation' if source else cfg['heldout_role'],first_action_mse=first_action_mse)
    write_json(directory/'metrics.json',dict(**extra,**score,first_action_mse=first_action_mse,
        horizon=h,initial=trace[0],final_training_update=trace[-1],
        selected_validation_mse=score['recon_mse'],checkpoint_sha256=sha(directory/'vae.pt'),
        heldout_role='source_validation' if source else cfg['heldout_role'],independent_reconstruction_test=False))


def ppo_command(cfg,j,out,smoke=False):
    h=j['horizon'];assert h in [4,8] and cfg['physical_unroll']%h==0
    return [sys.executable,'-m','latact.ppo_jax','--task','pen','--obs_mode','std',
        '--rep',str(Path(out)/'representation.pt'),'--seed',str(j['seed']),
        '--total_steps',str(4096 if smoke else cfg['total_steps']),
        '--num_envs',str(64 if smoke else cfg['num_envs']),'--unroll',str(cfg['physical_unroll']//h),
        '--epochs',str(1 if smoke else cfg['epochs']),'--minibatches',str(4 if smoke else cfg['minibatches']),
        '--hidden',cfg['policy_hidden'],'--lr','.0003','--gamma','.99','--lam','.95','--clip','.2','--ent_coef','0',
        '--init_logstd',str(math.log(cfg['latent_sigma'])),'--eval_every',str(cfg['eval_every']),
        '--eval_initial','--eval_envs',str(8 if smoke else 256),'--out',out]


def ppo(ident,out,smoke=False):
    from latact.action_reps import load_rep,save_rep
    from latact.validate_mjx import source_hashes
    cfg,manifest,j=job_for(PLAN,ident,None if smoke else out)
    if smoke:assert out.startswith(f'runs_gpu/{GROUP}/smoke/')
    validation=json.loads((ROOT/'runs_gpu'/GROUP/'validation/pen.json').read_text())
    assert validation['checks_passed'] and validation['source_hashes']==source_hashes()
    rep=load_rep(ROOT/j['representation'])
    assert (rep.dim,rep.act_dim,rep.chunk,rep.cond_mode)==(8,24,j['horizon'],'none')
    assert rep.meta['adapted_target']=='pen' and rep.meta['budget']==j['budget'] and rep.meta['seed']==j['seed']
    assert rep.meta['checkpoint_selection']=='best_validation_elbo'
    d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
    save_rep(rep,d/'representation.pt',**rep.meta)
    args=ppo_command(cfg,j,out,smoke)
    write_json(d/'launch.json',dict(job=j,command=args,core_sha256=sha(ROOT/j['representation'])))
    subprocess.run(args,cwd=ROOT,check=True)


def summarize():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,m=read_plan(PLAN);directory=ROOT/'runs_gpu'/GROUP/'summary';directory.mkdir(parents=True,exist_ok=True)
    fits=[];traces=[];policies=[];curves=[]
    def policy(job,horizon,reused=False):
        d=ROOT/job['out']
        if not (d/'DONE').exists():return
        a=pd.read_csv(d/'train.csv')
        method=job.get('method',job.get('condition'))
        meta=dict(method=method,budget=job['budget'],seed=job['seed'],horizon=horizon,reused=reused)
        policies.append(dict(**meta,late_success=float(a.eval_success.tail(3).mean()),
            final_success=float(a.eval_success.iloc[-1]),steps=int(a.step.iloc[-1])))
        initial=json.loads((d/'initial_eval.json').read_text())
        curves.append(dict(**meta,step=0,success=initial['eval_success']))
        curves.extend(dict(**meta,step=int(r.step),success=float(r.eval_success)) for r in a.itertuples())
    for j in m['jobs']:
        d=ROOT/j['out']
        if j['kind']=='ppo':policy(j,j['horizon']);continue
        if j['kind']=='source_vae' or not (d/'DONE').exists():continue
        a=json.loads((d/'metrics.json').read_text());meta={k:j[k] for k in ['method','budget','seed','horizon']}
        fits.append(dict(**meta,validation_mse=a['recon_mse'],first_action_mse=a['first_action_mse'],best_update=a['best_update']))
        traces.extend(dict(**meta,**r) for r in a['learning_curve'])
    _,h1=read_plan(Path(cfg['reuse_h1_plan']))
    for j in h1['jobs']:
        if j['kind']=='ppo':policy(j,1,reused=True)
        elif j['kind']=='adapt_vae' and (ROOT/j['out']/'DONE').exists():
            a=json.loads((ROOT/j['out']/'metrics.json').read_text())
            fits.append(dict(**{k:j[k] for k in ['method','budget','seed']},horizon=1,
                validation_mse=a['recon_mse'],first_action_mse=a['recon_mse'],best_update=a['best_update']))
    old=json.loads((ROOT/'experiments/transfer_suite_v1/manifest.json').read_text())
    for j in old['jobs']:
        if j['kind']=='ppo' and j.get('target')=='pen' and j.get('condition','').startswith('bc_'):
            policy(j,1,reused=True)
    for label,rows in [('vae_per_seed',fits),('vae_learning',traces),('rl_per_seed',policies),('rl_learning',curves)]:
        pd.DataFrame(rows).to_csv(directory/(label+'.csv'),index=False)
    if fits:
        pd.DataFrame(fits).groupby(['method','horizon','budget']).agg(validation_mse_mean=('validation_mse','mean'),
            validation_mse_sd=('validation_mse','std'),first_action_mse_mean=('first_action_mse','mean'),
            best_update_median=('best_update','median'),n=('seed','count')).reset_index().to_csv(directory/'vae_summary.csv',index=False)
    if policies:
        pd.DataFrame(policies).groupby(['method','horizon','budget']).agg(late_success_mean=('late_success','mean'),
            late_success_sd=('late_success','std'),n=('seed','count')).reset_index().to_csv(directory/'rl_summary.csv',index=False)
    if fits:
        fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained')
        f=pd.DataFrame(fits)
        for row,method in enumerate(['vae_scratch','vae_pretrained']):
            for col,budget in enumerate(cfg['budgets']):
                ax=axes[row,col]
                for h in [1,4,8]:
                    d=f[(f.method==method)&(f.budget==budget)&(f.horizon==h)]
                    if d.empty:continue
                    ax.scatter([h]*len(d),d.first_action_mse,label=f'H={h}, n={len(d)}',alpha=.75)
                ax.set(title=f'{method.removeprefix("vae_")}, {budget} demos',xlabel='Chunk length',ylabel='First-action validation MSE',xticks=[1,4,8])
                ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Pen few-demo VAE transfer: first-action reconstruction after best-validation checkpoint selection')
        fig.savefig(directory/'reconstruction.png',dpi=150);plt.close(fig)
    print(json.dumps(dict(adaptations_complete=sum(j['kind']=='adapt_vae' and (ROOT/j['out']/'DONE').exists() for j in m['jobs']),
        ppo_complete=sum(j['kind']=='ppo' and (ROOT/j['out']/'DONE').exists() for j in m['jobs']))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','fit','ppo','summarize'])
    p.add_argument('--job');p.add_argument('--out');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='fit':fit(a.job,a.out)
    elif a.action=='ppo':ppo(a.job,a.out,a.smoke)
    else:summarize()


if __name__=='__main__':main()
