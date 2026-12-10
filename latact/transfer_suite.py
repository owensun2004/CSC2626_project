"""Hammer cross-task transfer and paired Pen/Hammer few-demo adaptation study.

Historical v1 protocol: new Pen fits use latact.pen_vae_selection and the shared
best-validation trainer. This module preserves fixed-final fits for reproducing
the immutable v1 manifest only.
Source representations are reused by their actual source tasks (never their old
experiment label). Every target adaptation uses a fixed final checkpoint, with
no held-out-target selection. PPO sees a frozen decoder or a BC-initialized actor.
"""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import time

import numpy as np

from latact.transfer import ROOT, TASKS, sha, write_arrays, write_json, actuator_mapping, sampled_pool

PLAN = Path('experiments/transfer_suite_v1')
GROUP = 'transfer_suite_v1'
METHODS = ['bc_scratch', 'bc_pretrained', 'vae_scratch', 'vae_pretrained']
DEFAULTS = dict(group=GROUP, targets=['pen', 'hammer'], budgets=[2,4,8,16,20], seeds=[0,1,2],
                latent_dim=8, beta=.001, hidden=256, layers=3, source_vae_steps=20000,
                source_bc_steps=5000, adaptation_steps=20000, batch_size=256, lr=.001,
                source_bc_batch_size=512, val_episodes=5, split_seed=0, sampling_seed=0,
                representation_seed=0, train_examples=4000, validation_examples=1000,
                subset_seed_offset=1000, checkpoint_selection='fixed_final_for_target_adaptation',
                trace_updates=[0,100,500,1000,2500,5000,10000,20000],
                total_steps=50000000, num_envs=4096, unroll=32, epochs=4, minibatches=32,
                policy_hidden='512,256,128', obs_mode='std', eval_every=1000000,
                full_sigma=.2, latent_sigma=1., direct_sigma=.2,
                source_bc_inputs='24 common joint positions; fixed physical-range normalization',
                target_bc_inputs='standard observations; physical robot-joint normalization; other statistics from selected target demos',
                extra_arm_actions='BC learns native arm outputs; latent policies learn arms directly in PPO',
                source_pretraining_seed=0, target_test_selects_checkpoint=False)


def subsets(episodes, seed, budgets, val_episodes=5):
    eps = np.unique(episodes)
    held = np.random.RandomState(0).permutation(eps)[-val_episodes:]
    pool = np.array([e for e in eps if e not in held])
    order = np.random.RandomState(1000+seed).permutation(pool)
    assert max(budgets) <= len(pool)
    return {n:order[:n].tolist() for n in budgets}, held.tolist()


def source_label(tasks):
    return 'src_'+'_'.join(t for t in TASKS if t in tasks)


def command(action, job, out, plan=PLAN):
    return shlex.join(['python','-m','latact.transfer_suite',action,'--plan',str(plan),'--job',job,'--out',str(out)])


def prepare(plan=PLAN, root=ROOT, cfg=None):
    from latact.policy_transfer import physical_joint_interface
    from latact.action_reps import load_rep
    root, plan = Path(root), Path(plan)
    cfg = dict(DEFAULTS if cfg is None else cfg)
    mapping = actuator_mapping()
    interfaces = physical_joint_interface(mapping)
    base = root/plan
    write_json(base/'config.json',cfg,immutable=True)
    write_json(base/'actuator_mapping.json',mapping,immutable=True)
    write_json(base/'joint_interface.json',interfaces,immutable=True)
    demo_hashes={t:sha(root/'data'/f'{t}_human.npz') for t in TASKS}
    registry={}
    old=root/'experiments/transfer_pen_v1/specs'
    for spec_path in sorted(old.glob('*.json')):
        spec=json.loads(spec_path.read_text())
        path=Path(spec['out'])/'vae_none_z8_b0.001.pt'
        assert (root/path.parent/'DONE').exists(),path
        rep=load_rep(str(root/path))
        assert (rep.dim,rep.act_dim,rep.cond_mode)==(8,24,'none')
        assert set(rep.meta['source_tasks'])==set(spec['sources'])
        registry[frozenset(spec['sources'])]=dict(path=str(path),sha256=sha(root/path),dataset=spec['dataset'],
                                                   dataset_sha256=spec['dataset_sha256'],reused=True,sources=spec['sources'])
    jobs=[]
    def add(kind, ident, out, dependencies=(), **details):
        job=dict(id=ident,kind=kind,out=str(out),dependencies=list(dependencies),**details)
        job['command']=command('ppo' if kind=='ppo' else 'fit',ident,out,plan)
        jobs.append(job)
        return job
    hammer_sources=['relocate','pen','door']
    mixtures=[list(s) for n in (1,2,3) for s in itertools.combinations(hammer_sources,n)]
    for tasks in mixtures:
        key=frozenset(tasks)
        if key in registry:continue
        label=source_label(tasks)
        tr,ti,te=sampled_pool(root,tasks,'train',cfg['train_examples'],cfg,mapping)
        va,vi,ve=sampled_pool(root,tasks,'val',cfg['validation_examples'],cfg,mapping)
        dataset=Path('data')/cfg['group']/(label+'.npz')
        write_arrays(root/dataset,train_actions=tr,val_actions=va,train_provenance=ti,val_provenance=vi)
        out=Path('reps')/cfg['group']/'sources'/label
        job=add('source_vae',label,out,sources=tasks,dataset=str(dataset),dataset_sha256=sha(root/dataset),train=te,validation=ve,seed=0)
        registry[key]=dict(path=str(out/'vae.pt'),producer=job['id'],dataset=str(dataset),dataset_sha256=sha(root/dataset),reused=False,sources=tasks)
    for target in cfg['targets']:
        sources=[t for t in TASKS if t!=target]
        entry=registry[frozenset(sources)]
        with np.load(root/entry['dataset']) as source:
            arrays={k:source[k] for k in source.files}
        for split in ['train','val']:
            ids=arrays[split+'_provenance']; x=np.empty((len(ids),24),np.float32)
            for task in sources:
                rows=np.flatnonzero(ids[:,0]==TASKS.index(task))
                with np.load(root/'data'/f'{task}_human.npz') as data:
                    x[rows]=data['feat_hand'][ids[rows,1]][:,interfaces[task]['shared_qpos']]
                    np.testing.assert_array_equal(arrays[split+'_actions'][rows],data['actions'][ids[rows,1]][:,mapping['tasks'][task]['indices']])
                assert not np.isin(ids[:,0],TASKS.index(target)).any()
            arrays[split+'_hand']=x
        bcdata=Path('data')/cfg['group']/f'source_bc_for_{target}.npz'
        write_arrays(root/bcdata,**arrays)
        add('source_bc',f'source_bc_for_{target}',Path('reps')/cfg['group']/'sources'/f'bc_for_{target}',
            target=target,sources=sources,dataset=str(bcdata),dataset_sha256=sha(root/bcdata),seed=0)
    for target in cfg['targets']:
        with np.load(root/'data'/f'{target}_human.npz') as data:
            shared=mapping['tasks'][target]['indices']
            # Validate that the standard-state columns used in expanded BC are actual robot joints.
            np.testing.assert_allclose(data['feat_std'][:,:len(interfaces[target]['joint_mean'])],data['feat_hand'],atol=1e-5)
            _,held=subsets(data['episode'],0,cfg['budgets'])
            testmask=np.isin(data['episode'],held)
            testpath=Path('data')/cfg['group']/f'{target}_test.npz'
            write_arrays(root/testpath,actions=data['actions'][testmask],shared_actions=data['actions'][testmask][:,shared],
                         obs=data['feat_std'][testmask],episode=data['episode'][testmask],row=np.flatnonzero(testmask))
            for seed in cfg['seeds']:
                selected,_=subsets(data['episode'],seed,cfg['budgets'])
                for budget in cfg['budgets']:
                    mask=np.isin(data['episode'],selected[budget])
                    dataset=Path('data')/cfg['group']/f'{target}_n{budget}_s{seed}.npz'
                    write_arrays(root/dataset,actions=data['actions'][mask],shared_actions=data['actions'][mask][:,shared],
                                 obs=data['feat_std'][mask],episode=data['episode'][mask],row=np.flatnonzero(mask))
                    for method in METHODS:
                        prior=registry[frozenset(t for t in TASKS if t!=target)]
                        deps=[];init=None
                        if method=='vae_pretrained':
                            init=prior['path']
                            if 'producer' in prior:deps=[prior['producer']]
                        elif method=='bc_pretrained':
                            deps=[f'source_bc_for_{target}'];init=f'reps/{cfg["group"]}/sources/bc_for_{target}/actor.pkl'
                        ident=f'{target}_{method}_n{budget}_s{seed}'
                        out=Path('reps')/cfg['group']/'adaptation'/target/method/f'n{budget}'/f's{seed}'
                        add('adapt_vae' if method.startswith('vae') else 'adapt_bc',ident,out,deps,target=target,method=method,
                            budget=budget,seed=seed,episodes=selected[budget],held_out_episodes=held,
                            dataset=str(dataset),dataset_sha256=sha(root/dataset),test_dataset=str(testpath),test_sha256=sha(root/testpath),
                            initialization=init,source_tasks=prior['sources'] if init else [])
    for seed in cfg['seeds']:
        for sources in [None,['hammer'],*mixtures]:
            label='full' if sources is None else 'target_hammer' if sources==['hammer'] else source_label(sources)
            entry=None if sources is None else registry[frozenset(sources)]
            deps=[entry['producer']] if entry and 'producer' in entry else []
            out=f'runs_gpu/{cfg["group"]}/hammer_transfer/hammer/{label}/std/s{seed}'
            add('ppo',f'hammer_transfer_{label}_s{seed}',out,deps,target='hammer',seed=seed,study='hammer_transfer',condition=label,
                representation=None if entry is None else entry['path'],sources=sources or [],actor_checkpoint=None,
                representation_sha256=entry.get('sha256') if entry else None)
    for fit in list(jobs):
        if fit['kind'] not in ('adapt_bc','adapt_vae'):continue
        target,method,budget,seed=(fit[k] for k in ('target','method','budget','seed'))
        out=f'runs_gpu/{cfg["group"]}/demo_efficiency/{target}/{method}_n{budget}/std/s{seed}'
        add('ppo','ppo_'+fit['id'],out,[fit['id']],target=target,seed=seed,study='demo_efficiency',condition=method,
            budget=budget,representation=str(Path(fit['out'])/'vae.pt') if fit['kind']=='adapt_vae' else None,
            actor_checkpoint=str(Path(fit['out'])/'actor.pkl') if fit['kind']=='adapt_bc' else None)
    from collections import Counter
    counts=dict(Counter(j['kind'] for j in jobs))
    assert counts==dict(source_vae=3,source_bc=2,adapt_bc=60,adapt_vae=60,ppo=147),counts
    assert len({j['out'] for j in jobs})==len(jobs)
    manifest=dict(config=str(plan/'config.json'),counts=counts,total_training_jobs=len(jobs),
                  reused_source_vaes=list(registry.values()),original_demo_sha256=demo_hashes,jobs=jobs)
    write_json(base/'manifest.json',manifest,immutable=True)
    for name,selected in [('supervised',[j for j in jobs if j['kind']!='ppo']),('ppo',[j for j in jobs if j['kind']=='ppo'])]:
        path=base/(name+'.txt'); text='\n'.join(j['command'] for j in selected)+'\n'
        assert not path.exists() or path.read_text()==text,path
        path.write_text(text)
    print(json.dumps(dict(counts=counts,total=len(jobs),reused_models=sum(e['reused'] for e in registry.values())),indent=2))
    return manifest


def read_plan(plan=PLAN):
    plan=ROOT/plan
    return json.loads((plan/'config.json').read_text()),json.loads((plan/'manifest.json').read_text())


def job_for(plan, ident, out=None):
    cfg,manifest=read_plan(plan)
    job=next(j for j in manifest['jobs'] if j['id']==ident)
    if out is not None:assert out==job['out'],(out,job['out'])
    byid={j['id']:j for j in manifest['jobs']}
    for dep in job['dependencies']:
        assert (ROOT/byid[dep]['out']/'DONE').exists(),f'Unfinished prerequisite: {dep}'
    return cfg,manifest,job


def tensors(path):
    import torch
    with np.load(path) as data:
        return {k:torch.as_tensor(data[k],dtype=torch.float32) for k in data.files if k not in ('episode','row')}


def fit(plan,ident,out):
    import torch
    from latact.action_reps import CVAE,VAERep,load_rep,save_rep
    from latact.policy_transfer import actor,export_actor,import_actor,expand_actor,target_rms,normalize
    cfg,manifest,job=job_for(plan,ident,out)
    if job['kind']=='adapt_vae' and cfg.get('checkpoint_selection') != 'fixed_final_for_target_adaptation':
        raise ValueError('Use latact.pen_vae_selection for shared best-validation VAE training; this is the legacy v1 fitter')
    assert sha(ROOT/job['dataset'])==job['dataset_sha256']
    for task in (job.get('sources') or [job.get('target')]):
        if task:assert sha(ROOT/'data'/f'{task}_human.npz')==manifest['original_demo_sha256'][task]
    torch.set_num_threads(1);torch.manual_seed(job['seed'])
    directory=ROOT/out;directory.mkdir(parents=True,exist_ok=True)
    interfaces=json.loads((ROOT/plan/'joint_interface.json').read_text())
    mapping=json.loads((ROOT/plan/'actuator_mapping.json').read_text())
    write_json(directory/'args.json',dict(config=cfg,job=job,initialization_sha256=sha(ROOT/job['initialization']) if job.get('initialization') else None))
    if job['kind']=='source_vae':
        from latact.train_reps import train_vae
        d=tensors(ROOT/job['dataset'])
        tr=dict(a=d['train_actions'],cond=np.empty((len(d['train_actions']),0),np.float32))
        va=dict(a=d['val_actions'],cond=np.empty((len(d['val_actions']),0),np.float32))
        rep,metrics=train_vae(tr,va,cfg['latent_dim'],cfg['beta'],'none',cfg['source_vae_steps'],'cpu',
                              seed=0,hidden=cfg['hidden'],layers=cfg['layers'])
        save_rep(rep,directory/'vae.pt',source_tasks=job['sources'],canonical_actuators=mapping['canonical_actuators'],
                 source_dataset_sha256=job['dataset_sha256'],seed=0,checkpoint_selection='source_validation_elbo')
        write_json(directory/'metrics.json',metrics)
        return
    data=tensors(ROOT/job['dataset'])
    source_bc=job['kind']=='source_bc'
    is_vae=job['kind']=='adapt_vae'
    if source_bc:
        target=job['target'];assert target not in job['sources']
        mean=np.array(interfaces['pen']['shared_mean'],np.float32)
        var=np.square(np.array(interfaces['pen']['shared_std'],np.float32))-1e-8
        rms=(mean,var,float(len(data['train_hand'])))
        x=torch.from_numpy(normalize(data['train_hand'].numpy(),rms)); y=data['train_actions']
        xv=torch.from_numpy(normalize(data['val_hand'].numpy(),rms));yv=data['val_actions']
        net=actor(24,24)
        steps=cfg['source_bc_steps'];batch_size=cfg['source_bc_batch_size']
    else:
        assert sha(ROOT/job['test_dataset'])==job['test_sha256']
        test=tensors(ROOT/job['test_dataset']);target=job['target']
        with np.load(ROOT/job['dataset']) as d:
            assert set(np.unique(d['episode']).tolist())==set(job['episodes'])
            assert set(job['episodes']).isdisjoint(job['held_out_episodes'])
        steps=cfg['adaptation_steps'];batch_size=cfg['batch_size']
        if is_vae:
            if job['initialization']:
                rep=load_rep(str(ROOT/job['initialization']))
                assert set(rep.meta['source_tasks'])==set(t for t in TASKS if t!=target)
                net=rep.vae
            else:net=CVAE(24,0,cfg['latent_dim'],cfg['hidden'],cfg['layers'])
            rep=VAERep(net,'none');y=data['shared_actions'];yv=test['shared_actions'];x=xv=None
        else:
            rms=target_rms(data['obs'].numpy(),target,interfaces)
            x=torch.from_numpy(normalize(data['obs'].numpy(),rms));y=data['actions']
            xv=torch.from_numpy(normalize(test['obs'].numpy(),rms));yv=test['actions']
            net=actor(x.shape[1],y.shape[1])
            if job['initialization']:
                prior=pickle.load(open(ROOT/job['initialization'],'rb'))
                assert set(prior['args']['source_tasks'])==set(t for t in TASKS if t!=target)
                common=mapping['tasks'][target]['indices']
                pi=expand_actor(prior['params']['pi'],x.shape[1],y.shape[1],interfaces[target]['shared_qpos'],common)
                import_actor(net,pi)
    # Independent sampling generator pairs batches across scratch/pretrained fits.
    rng=torch.Generator().manual_seed(7000+job['seed'])
    torch.manual_seed(9000+job['seed'])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4) if is_vae else torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    trace=[];started=time.monotonic()
    @torch.no_grad()
    def measure(update):
        net.eval()
        if is_vae:
            def rec(a):
                c=torch.empty((len(a),0));return net.decode(net.encode(a,c)[0],c)
            pred,predv=rec(y),rec(yv)
        else:pred,predv=net(x),net(xv)
        row=dict(update=update,train_mse=float(((pred-y)**2).mean()),
                 heldout_mse=float(((predv-yv)**2).mean()),elapsed_seconds=time.monotonic()-started,
                 heldout_role='source_validation' if source_bc else 'target_test_not_used_for_selection')
        trace.append(row);write_json(directory/'learning.json',trace)
        print(json.dumps(row),flush=True);net.train()
    measure(0)
    for i in range(1,steps+1):
        idx=torch.randint(len(y),(batch_size,),generator=rng)
        if is_vae:
            rec,mu,lv=net(y[idx],torch.empty((batch_size,0)))
            loss=(rec-y[idx]).square().sum(-1).mean()+cfg['beta']*.5*(mu.square()+lv.exp()-1-lv).sum(-1).mean()
        else:loss=(net(x[idx])-y[idx]).square().mean()
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite supervised loss at {i}')
        opt.zero_grad();loss.backward();opt.step();sched.step()
        if i in cfg['trace_updates'] or i==steps:measure(i)
    assert all(torch.isfinite(p).all() for p in net.state_dict().values())
    if is_vae:
        save_rep(rep,directory/'vae.pt',source_tasks=job['source_tasks'],adapted_target=target,budget=job['budget'],
                 seed=job['seed'],checkpoint_selection='fixed_final',updates=steps,
                 train_episodes=job['episodes'],held_out_episodes=job['held_out_episodes'],canonical_actuators=mapping['canonical_actuators'])
    else:
        ck=dict(format='supervised_actor_v1',params=dict(pi=export_actor(net)),obs_rms=rms,
                args=dict(task=target if not source_bc else 'shared_hand',obs_mode='std' if not source_bc else 'shared_hand',
                          rep='full',hidden=[512,256,128],seed=job['seed'],source_tasks=job.get('sources',job.get('source_tasks',[])),
                          budget=job.get('budget'),checkpoint_selection='fixed_final',updates=steps))
        with (directory/'actor.pkl').open('wb') as f:pickle.dump(ck,f)
    write_json(directory/'metrics.json',dict(final=trace[-1],initial=trace[0],steps=steps,checkpoint_selection='fixed_final',
                                            evaluation_action_scope='shared_24_hand' if is_vae or source_bc else 'all_native_actuators'))


def ppo(plan,ident,out,smoke=False):
    from latact.action_reps import HybridRep,load_rep,save_rep
    from latact.validate_mjx import source_hashes
    cfg,manifest,job=job_for(plan,ident,None if smoke else out)
    if smoke:
        assert out.startswith(f'runs_gpu/{cfg["group"]}/smoke/'), 'Smoke tests must use separate output paths'
    report=ROOT/'runs_gpu'/cfg['group']/'validation'/f'{job["target"]}.json'
    validation=json.loads(report.read_text())
    assert validation['checks_passed'] and validation['source_hashes']==source_hashes(),report
    directory=ROOT/out;directory.mkdir(parents=True,exist_ok=True)
    rep_path='full'
    if job['representation']:
        corepath=ROOT/job['representation']
        if job.get('representation_sha256'):assert sha(corepath)==job['representation_sha256']
        rep=load_rep(str(corepath));assert (rep.dim,rep.act_dim,rep.cond_mode)==(8,24,'none')
        if job['target']=='hammer':rep=HybridRep(rep,26,list(range(2,26)))
        rep_path=str(Path(out)/'representation.pt')
        save_rep(rep,ROOT/rep_path,core_sha256=sha(corepath),core_path=job['representation'],study=cfg['group'],target=job['target'])
    args=[sys.executable,'-m','latact.ppo_jax','--task',job['target'],'--obs_mode','std','--rep',rep_path,'--seed',str(job['seed']),
          '--total_steps',str(4096 if smoke else cfg['total_steps']), '--num_envs',str(64 if smoke else cfg['num_envs']),
          '--unroll','32','--epochs',str(1 if smoke else cfg['epochs']),'--minibatches',str(4 if smoke else cfg['minibatches']),
          '--hidden',cfg['policy_hidden'],'--lr','.0003','--eval_every',str(cfg['eval_every']),'--eval_initial',
          '--eval_envs',str(8 if smoke else 256),'--init_logstd',str(math.log(cfg['latent_sigma'] if job['representation'] else cfg['full_sigma'])),
          '--out',out]
    if job['representation'] and job['target']=='hammer':args+=['--direct_init_logstd',str(math.log(cfg['direct_sigma']))]
    if job['actor_checkpoint']:args+=['--actor_checkpoint',job['actor_checkpoint']]
    write_json(directory/'launch.json',dict(job=job,command=args,core_sha256=sha(ROOT/job['representation']) if job['representation'] else None,
                                          source_hashes={name:sha(ROOT/'latact'/name) for name in ['ppo_jax.py','action_reps.py','policy_transfer.py','transfer_suite.py']}))
    print(shlex.join(args),flush=True)
    subprocess.run(args,cwd=ROOT,check=True)


def summarize(plan=PLAN):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,manifest=read_plan(plan)
    root=ROOT/'runs_gpu'/cfg['group'];out=root/'summary';out.mkdir(parents=True,exist_ok=True)
    fits=[];traces=[];rl=[]
    for job in manifest['jobs']:
        directory=ROOT/job['out']
        if job['kind'].startswith('adapt') and (directory/'metrics.json').exists():
            metrics=json.loads((directory/'metrics.json').read_text())
            meta={k:job[k] for k in ['target','method','budget','seed']}
            fits.append(dict(**meta,complete=(directory/'DONE').exists(),**{k:v for k,v in metrics['final'].items() if k!='heldout_role'},
                             initial_heldout_mse=metrics['initial']['heldout_mse']))
            for row in json.loads((directory/'learning.json').read_text()):traces.append(dict(**meta,**row))
        if job['kind']=='ppo' and (directory/'train.csv').exists():
            try:d=pd.read_csv(directory/'train.csv').dropna(subset=['eval_success'])
            except (pd.errors.EmptyDataError,KeyError):continue
            if d.empty:continue
            initial=json.loads((directory/'initial_eval.json').read_text())
            x=np.r_[0,d.step];y=np.r_[initial['eval_success'],d.eval_success]
            reached=x[y>=.9]
            rl.append(dict(target=job['target'],study=job['study'],condition=job['condition'],budget=job.get('budget',0),seed=job['seed'],
                           complete=(directory/'DONE').exists(),step=int(d.step.iloc[-1]),late_success=float(d.eval_success.tail(3).mean()),
                           final_success=float(d.eval_success.iloc[-1]),success_auc=float(np.trapezoid(y,x)/x[-1]),
                           first_90_steps=float(reached[0]) if len(reached) else np.nan,final_return=float(d.eval_return.iloc[-1])))
    pd.DataFrame(traces).to_csv(out/'supervised_learning.csv',index=False)
    for name,rows in [('supervised_per_seed',fits),('rl_per_seed',rl)]:
        df=pd.DataFrame(rows);df.to_csv(out/(name+'.csv'),index=False)
        if df.empty:continue
        if name=='supervised_per_seed':
            complete=df[df.complete]
            if complete.empty:continue
            grouped=complete.groupby(['target','method','budget']).heldout_mse.agg(['mean','std','count']).reset_index()
            grouped.to_csv(out/'supervised_summary.csv',index=False)
            fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
            for i,target in enumerate(cfg['targets']):
                for k,kind in enumerate(['vae','bc']):
                    ax=axes[i,k]
                    for method in [kind+'_scratch',kind+'_pretrained']:
                        a=grouped[(grouped.target==target)&(grouped.method==method)]
                        if len(a):ax.errorbar(a.budget,a['mean'],yerr=a['std'].fillna(0),marker='o',label=method)
                    ax.set(title=f'{target}: '+('24-hand-action reconstruction' if kind=='vae' else 'native BC prediction'),xlabel='Target training episodes',ylabel='Held-out action MSE')
                    ax.set_xticks(cfg['budgets']);ax.legend();ax.grid(alpha=.2)
            fig.savefig(out/'demo_reconstruction.png',dpi=160);plt.close(fig)
        else:
            complete=df[df.complete]
            if complete.empty:continue
            complete.groupby(['study','target','condition','budget']).agg(n=('seed','count'),mean_success=('late_success','mean'),sd_success=('late_success','std'),
                mean_auc=('success_auc','mean'),sd_auc=('success_auc','std')).to_csv(out/'rl_summary.csv')
            fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
            for ax,target in zip(axes,cfg['targets']):
                for method in METHODS:
                    a=complete[(complete.study=='demo_efficiency')&(complete.target==target)&(complete.condition==method)]
                    if len(a):
                        b=a.groupby('budget').late_success.agg(['mean','std']).reset_index()
                        ax.errorbar(b.budget,b['mean'],yerr=b['std'].fillna(0),marker='o',label=method)
                ax.set(title=target,xlabel='Target training episodes',ylabel='Late PPO success',ylim=(-.03,1.03));ax.set_xticks(cfg['budgets']);ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=8)
            fig.savefig(out/'demo_efficiency_ppo.png',dpi=160);plt.close(fig)
    write_json(out/'progress.json',dict(planned_fits=125,completed_fits=sum((ROOT/j['out']/'DONE').exists() for j in manifest['jobs'] if j['kind']!='ppo'),
                                       planned_ppo=147,completed_ppo=sum((ROOT/j['out']/'DONE').exists() for j in manifest['jobs'] if j['kind']=='ppo')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','fit','ppo','summarize'])
    p.add_argument('--plan',type=Path,default=PLAN);p.add_argument('--job');p.add_argument('--out');p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.plan)
    elif a.action=='summarize':summarize(a.plan)
    else:
        if not a.job or not a.out:p.error('fit/ppo require --job and --out')
        if a.action=='fit':fit(a.plan,a.job,a.out)
        else:ppo(a.plan,a.job,a.out,a.smoke)


if __name__=='__main__':main()
