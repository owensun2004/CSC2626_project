"""H1 few-demo transfer to Relocate/Door/Hammer; completed Pen results are reused."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np

from latact.transfer import ROOT,TASKS,sha,write_json,write_arrays,actuator_mapping,sampled_pool
from latact.transfer_suite import subsets,read_plan,job_for

GROUP='transfer_h1_all_v1'
PLAN=Path('experiments')/GROUP
TARGETS=['relocate','door','hammer']


def command(action,ident,out):
    return shlex.join(['python','-m','latact.transfer_h1_all',action,'--job',ident,'--out',out])


def check_reused_policy(folder,core,seed,cfg,mapping):
    """The existing source-only Hammer runs are valid zero-demo controls."""
    import torch
    from latact.action_reps import load_rep
    folder=ROOT/folder;assert (folder/'DONE').exists()
    args=json.loads((folder/'args.json').read_text())
    expected=dict(task='hammer',obs_mode='std',seed=seed,total_steps=50000000,num_envs=4096,unroll=32,
        epochs=4,minibatches=32,lr=.0003,gamma=.99,lam=.95,clip=.2,ent_coef=0.,hidden='512,256,128',
        init_logstd=0.,direct_init_logstd=math.log(cfg['direct_sigma']),eval_every=1000000,eval_envs=256)
    assert all(args.get(k)==v for k,v in expected.items())
    assert not any(args.get(k) for k in ['bc_demos','bc_checkpoint','actor_checkpoint'])
    old=load_rep(ROOT/args['rep']);reference=load_rep(ROOT/core)
    assert old.kind=='hybrid' and old.shared_indices==mapping['tasks']['hammer']['indices']
    assert all(torch.equal(v,old.shared.state_dict()[k]) for k,v in reference.state_dict().items())
    import pandas as pd
    a=pd.read_csv(folder/'train.csv');assert int(a.step.iloc[-1])==49938432
    return {str(p.relative_to(ROOT)):sha(p) for p in [folder/n for n in
        ['args.json','train.csv','initial_eval.json','best.pkl','last.pkl','representation.pt']]}


def prepare():
    from latact.action_reps import load_rep
    from latact.validate_mjx import source_hashes
    cfg,pen=read_plan(Path('experiments/pen_vae_selection_v1'))
    cfg=dict(cfg,group=GROUP,targets=TARGETS,budgets=[0,2,4,8,16,20],conditioning='none',horizon=1,
        source_tasks='All three other tasks; exclude target from source training and validation',
        source_vae_steps=20000,direct_sigma=.2,representation_seed=0,sampling_seed=0,
        train_examples=4000,validation_examples=1000,
        zero_demo='Frozen source-only VAE or frozen random VAE, with no target fitting or selection',
        policy_bc=False,shared_action_dim=24,
        extra_arm_actions='Native extra arm outputs are learned directly by PPO; initial sigma 0.2',
        target_validation='Five additional whole episodes at positive budgets; none used for selection at zero',
        reused_pen='pen_vae_selection_v1 plus transfer_pen_v1 and random_vae_pen_v1 zero-demo controls')
    base=ROOT/PLAN;write_json(base/'config.json',cfg,immutable=True)
    mapping=actuator_mapping();write_json(base/'actuator_mapping.json',mapping,immutable=True)
    hashes={t:sha(ROOT/f'data/{t}_human.npz') for t in TASKS}
    jobs=[];priors={};random={};reused=[]
    def add(kind,ident,out,dependencies=(),**kw):
        j=dict(id=ident,kind=kind,out=out,dependencies=list(dependencies),**kw)
        j['command']=command('ppo' if kind=='ppo' else 'fit',ident,out);jobs.append(j);return j
    for target in TARGETS:
        sources=[t for t in TASKS if t!=target]
        if target=='hammer':
            core='reps/transfer_suite_v1/sources/src_relocate_pen_door/vae.pt'
            rep=load_rep(ROOT/core)
            assert (rep.dim,rep.act_dim,rep.cond_mode,rep.chunk)==(8,24,'none',1)
            assert set(rep.meta['source_tasks'])==set(sources)
            assert rep.meta['checkpoint_selection']=='source_validation_elbo'
            priors[target]=dict(path=core,sha256=sha(ROOT/core),dependencies=[],sources=sources,reused=True)
        else:
            tr,ti,te=sampled_pool(ROOT,sources,'train',4000,cfg,mapping)
            va,vi,ve=sampled_pool(ROOT,sources,'val',1000,cfg,mapping)
            assert not np.isin(np.r_[ti[:,0],vi[:,0]],TASKS.index(target)).any()
            for task in sources:assert set(te[task]['available_episodes']).isdisjoint(ve[task]['available_episodes'])
            dataset=f'data/{GROUP}/source_for_{target}.npz'
            write_arrays(ROOT/dataset,train_actions=tr,val_actions=va,train_provenance=ti,val_provenance=vi)
            out=f'reps/{GROUP}/sources/for_{target}'
            j=add('source_vae',f'source_for_{target}',out,target=target,seed=0,source_tasks=sources,
                dataset=dataset,dataset_sha256=sha(ROOT/dataset),train=te,validation=ve)
            priors[target]=dict(path=out+'/vae.pt',dependencies=[j['id']],sources=sources,reused=False)
    for seed in cfg['seeds']:
        path=f'reps/random_vae_pen_v1/s{seed}/vae.pt';r=load_rep(ROOT/path)
        assert (r.dim,r.act_dim,r.cond_mode,r.chunk)==(8,24,'none',1)
        assert r.meta['supervised_updates']==0 and r.meta['random_initialization_only'] and r.meta['no_demo_normalization']
        random[str(seed)]=dict(path=path,sha256=sha(ROOT/path),supervised_updates=0)
    for target in TARGETS:
        prior=priors[target]
        with np.load(ROOT/f'data/{target}_human.npz') as d:
            shared=mapping['tasks'][target]['indices']
            _,held=subsets(d['episode'],0,[2,4,8,16,20])
            mask=np.isin(d['episode'],held);validation=f'data/{GROUP}/{target}_validation.npz'
            write_arrays(ROOT/validation,shared_actions=d['actions'][mask][:,shared],episode=d['episode'][mask],row=np.flatnonzero(mask))
            for seed in cfg['seeds']:
                selected,_=subsets(d['episode'],seed,[2,4,8,16,20])
                for budget in cfg['budgets']:
                    if budget:
                        mask=np.isin(d['episode'],selected[budget]);dataset=f'data/{GROUP}/{target}_n{budget}_s{seed}.npz'
                        write_arrays(ROOT/dataset,shared_actions=d['actions'][mask][:,shared],episode=d['episode'][mask],row=np.flatnonzero(mask))
                    for method in ['vae_scratch','vae_pretrained']:
                        pre=method=='vae_pretrained';ident=f'{target}_{method}_n{budget}_s{seed}'
                        deps=[]
                        if budget:
                            out=f'reps/{GROUP}/adaptation/{target}/{method}/n{budget}/s{seed}'
                            fit=add('adapt_vae',ident,out,prior['dependencies'] if pre else [],target=target,method=method,
                                budget=budget,seed=seed,episodes=selected[budget],validation_episodes=held,
                                dataset=dataset,dataset_sha256=sha(ROOT/dataset),validation_dataset=validation,
                                validation_sha256=sha(ROOT/validation),initialization=prior['path'] if pre else None,
                                initialization_sha256=prior.get('sha256') if pre else None,source_tasks=prior['sources'] if pre else [])
                            representation=out+'/vae.pt';deps=[fit['id']];core_sha=None
                        else:
                            core=prior if pre else random[str(seed)]
                            representation=core['path'];deps=prior['dependencies'] if pre else [];core_sha=core.get('sha256')
                        if target=='hammer' and budget==0 and pre:
                            old=f'runs_gpu/transfer_suite_v1/hammer_transfer/hammer/src_relocate_pen_door/std/s{seed}'
                            verified=check_reused_policy(old,representation,seed,cfg,mapping)
                            reused.append(dict(target=target,method=method,budget=0,seed=seed,out=old,files_sha256=verified))
                            continue
                        out=f'runs_gpu/{GROUP}/demo_efficiency/{target}/{method}_n{budget}/std/s{seed}'
                        add('ppo','ppo_'+ident,out,deps,target=target,method=method,condition=method,budget=budget,seed=seed,
                            representation=representation,representation_sha256=core_sha,actor_checkpoint=None,horizon=1)
    counts=dict(Counter(j['kind'] for j in jobs));assert counts==dict(source_vae=2,adapt_vae=90,ppo=105),counts
    assert len({j['out'] for j in jobs})==197
    owners={j['id']:('local' if j['seed']==0 and (j['budget'] in [2,8] or (j['budget']==0 and j['method']=='vae_scratch')) else 'fir')
            for j in jobs if j['kind']=='ppo'}
    assert list(owners.values()).count('local')==15
    m=dict(group=GROUP,counts=counts,total_training_jobs=197,jobs=jobs,original_demo_sha256=hashes,
        source_priors=priors,random_models=random,reused_ppo=reused,total_result_ppo=108,reused_pen_plan='experiments/pen_vae_selection_v1')
    write_json(base/'manifest.json',m,immutable=True);write_json(base/'ownership.json',dict(jobs=owners),immutable=True)
    for name,ppo in [('supervised',False),('ppo',True)]:
        text='\n'.join(j['command'] for j in jobs if (j['kind']=='ppo')==ppo)+'\n';p=base/(name+'.txt')
        assert not p.exists() or p.read_text()==text;p.write_text(text)
    for target in ['door','hammer']:
        p=ROOT/f'runs_gpu/temporal_v1/validation/{target}.json';v=json.loads(p.read_text())
        assert v['checks_passed'] and v['source_hashes']==source_hashes()
        dest=ROOT/f'runs_gpu/{GROUP}/validation/{target}.json';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    files=['latact/transfer_h1_all.py','latact/train_reps.py','latact/ppo_jax.py','latact/action_reps.py','latact/envs.py',
           'latact/mjx_env.py','latact/demos.py','scripts/run_transfer_suite.py']
    write_json(base/'source_hashes.json',{p:sha(ROOT/p) for p in files},immutable=True)
    print(json.dumps(dict(counts=counts,reused_ppo=3,local_ppo=15,fir_ppo=90)))


def fit(ident,out):
    import torch
    from latact.action_reps import load_rep,save_rep
    from latact.train_reps import train_vae,evaluate
    cfg,m,j=job_for(PLAN,ident,out);torch.set_num_threads(1)
    assert sha(ROOT/j['dataset'])==j['dataset_sha256']
    source=j['kind']=='source_vae';splits=[]
    if source:
        assert j['target'] not in j['source_tasks']
        with np.load(ROOT/j['dataset']) as d:
            for key in ['train_actions','val_actions']:
                a=d[key];splits.append(dict(a=a,cond=np.empty((len(a),0),np.float32)))
    else:
        assert set(j['episodes']).isdisjoint(j['validation_episodes']) and len(j['episodes'])==j['budget']
        for key,digest,eps in [('dataset','dataset_sha256','episodes'),('validation_dataset','validation_sha256','validation_episodes')]:
            assert sha(ROOT/j[key])==j[digest]
            with np.load(ROOT/j[key]) as d:
                assert set(np.unique(d['episode']))==set(j[eps])
                a=d['shared_actions'];splits.append(dict(a=a,cond=np.empty((len(a),0),np.float32)))
    initial=None
    if j.get('initialization'):
        if j.get('initialization_sha256'):assert sha(ROOT/j['initialization'])==j['initialization_sha256']
        r=load_rep(ROOT/j['initialization']);assert (r.dim,r.act_dim,r.cond_mode,r.chunk)==(8,24,'none',1)
        assert set(r.meta['source_tasks'])==set(t for t in TASKS if t!=j['target']);initial=r.vae
    d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
    write_json(d/'args.json',dict(config=cfg,job=j,initialization_sha256=sha(ROOT/j['initialization']) if initial is not None else None))
    trace=[]
    def record(row):trace.append(row);write_json(d/'learning.json',trace);print(json.dumps(row),flush=True)
    rep,extra=train_vae(*splits,8,.001,'none',20000,'cpu',seed=j['seed'],hidden=256,layers=3,bs=256,lr=.001,
                        initial_vae=initial,trace_callback=record)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    torch.manual_seed(12345);score=evaluate(rep,splits[1]['a'],splits[1]['cond'],n_prior=256)
    save_rep(rep,d/'vae.pt',**extra,**score,source_tasks=j['source_tasks'],adapted_target=None if source else j['target'],
             budget=j.get('budget'),seed=j['seed'],train_episodes=j.get('episodes'),validation_episodes=j.get('validation_episodes'))
    write_json(d/'metrics.json',dict(**extra,**score,initial=trace[0],final_training_update=trace[-1],
        selected_validation_mse=score['recon_mse'],checkpoint_sha256=sha(d/'vae.pt'),
        heldout_role='source_validation' if source else 'target_validation_used_for_selection'))


def ppo_command(cfg,j,out,smoke=False):
    return [sys.executable,'-m','latact.ppo_jax','--task',j['target'],'--obs_mode','std','--rep',out+'/representation.pt',
        '--seed',str(j['seed']),'--total_steps',str(4096 if smoke else cfg['total_steps']),
        '--num_envs',str(64 if smoke else cfg['num_envs']),'--unroll','32','--epochs',str(1 if smoke else cfg['epochs']),
        '--minibatches',str(4 if smoke else cfg['minibatches']),'--hidden',cfg['policy_hidden'],'--lr','.0003',
        '--init_logstd','0','--direct_init_logstd',str(math.log(cfg['direct_sigma'])),
        '--eval_every',str(cfg['eval_every']),'--eval_envs',str(8 if smoke else 256),'--eval_initial','--out',out]


def ppo(ident,out,smoke=False):
    from latact.action_reps import HybridRep,load_rep,save_rep
    from latact.validate_mjx import source_hashes
    cfg,m,j=job_for(PLAN,ident,None if smoke else out)
    if smoke:assert out.startswith(f'runs_gpu/{GROUP}/smoke/')
    v=json.loads((ROOT/f'runs_gpu/{GROUP}/validation/{j["target"]}.json').read_text())
    assert v['checks_passed'] and v['source_hashes']==source_hashes()
    if j.get('representation_sha256'):assert sha(ROOT/j['representation'])==j['representation_sha256']
    shared=load_rep(ROOT/j['representation']);assert (shared.dim,shared.act_dim,shared.cond_mode,shared.chunk)==(8,24,'none',1)
    if j['budget']:
        assert shared.meta['checkpoint_selection']=='best_validation_elbo' and shared.meta['adapted_target']==j['target']
    elif j['method']=='vae_scratch':assert shared.meta['supervised_updates']==0
    else:assert set(shared.meta['source_tasks'])==set(t for t in TASKS if t!=j['target'])
    mapping=json.loads((ROOT/PLAN/'actuator_mapping.json').read_text())['tasks'][j['target']]
    rep=HybridRep(shared,mapping['native_dim'],mapping['indices'])
    d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
    save_rep(rep,d/'representation.pt',target=j['target'],budget=j['budget'],seed=j['seed'],
             core_sha256=sha(ROOT/j['representation']),core_path=j['representation'])
    args=ppo_command(cfg,j,out,smoke);write_json(d/'launch.json',dict(job=j,command=args,core_sha256=sha(ROOT/j['representation'])))
    subprocess.run(args,cwd=ROOT,check=True)


def summarize():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,m=read_plan(PLAN);directory=ROOT/f'runs_gpu/{GROUP}/summary';directory.mkdir(parents=True,exist_ok=True)
    rows=[];fits=[];curves=[];traces=[]
    def result(j,reused=False):
        d=ROOT/j['out']
        if not (d/'DONE').exists():return
        a=pd.read_csv(d/'train.csv');meta={k:j[k] for k in ['target','method','budget','seed']}
        rows.append(dict(**meta,reused=reused,late_success=float(a.eval_success.tail(3).mean()),
                         final_success=float(a.eval_success.iloc[-1]),steps=int(a.step.iloc[-1])))
        initial=json.loads((d/'initial_eval.json').read_text());curves.append(dict(**meta,step=0,success=initial['eval_success']))
        curves.extend(dict(**meta,step=int(r.step),success=float(r.eval_success)) for r in a.itertuples())
    for j in m['jobs']:
        if j['kind']=='ppo':result(j);continue
        if j['kind']!='adapt_vae' or not (ROOT/j['out']/'DONE').exists():continue
        a=json.loads((ROOT/j['out']/'metrics.json').read_text());meta={k:j[k] for k in ['target','method','budget','seed']}
        fits.append(dict(**meta,validation_mse=a['recon_mse'],best_update=a['best_update']))
        traces.extend(dict(**meta,**r) for r in a['learning_curve'])
    for j in m['reused_ppo']:
        assert all(sha(ROOT/p)==h for p,h in j['files_sha256'].items());result(j,True)
    for name,data in [('rl_per_seed',rows),('rl_learning',curves),('vae_per_seed',fits),('vae_learning',traces)]:
        pd.DataFrame(data).to_csv(directory/(name+'.csv'),index=False)
    if fits:
        pd.DataFrame(fits).groupby(['target','method','budget']).agg(validation_mse_mean=('validation_mse','mean'),
            validation_mse_sd=('validation_mse','std'),best_update_median=('best_update','median'),n=('seed','count')).reset_index().to_csv(directory/'vae_summary.csv',index=False)
    if rows:
        summary=pd.DataFrame(rows).groupby(['target','method','budget']).agg(mean_success=('late_success','mean'),
            sd_success=('late_success','std'),n=('seed','count')).reset_index();summary.to_csv(directory/'rl_summary.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained',sharey=True)
        for ax,target in zip(axes,TARGETS):
            for method,color,label in [('vae_scratch','C0','Random init.'),('vae_pretrained','C1','Pretrained')]:
                a=summary[(summary.target==target)&(summary.method==method)]
                if not a.empty:ax.errorbar(a.budget,a.mean_success*100,yerr=a.sd_success.fillna(0)*100,fmt='o-',color=color,label=label,capsize=3)
            ax.set(title=target.title(),xlabel='Target training demos',xticks=cfg['budgets'],ylim=(-2,106));ax.grid(axis='y',alpha=.2)
            ax.legend(frameon=False)
        axes[0].set_ylabel('Success rate (%)');fig.suptitle('H=1 VAE transfer · completed runs; mean ± seed SD')
        fig.savefig(directory/'sr_vs_demos.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(completed_new_ppo=sum(j['kind']=='ppo' and (ROOT/j['out']/'DONE').exists() for j in m['jobs']),reused_ppo=3)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','fit','ppo','summarize'])
    p.add_argument('--job');p.add_argument('--out');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='fit':fit(a.job,a.out)
    elif a.action=='ppo':ppo(a.job,a.out,a.smoke)
    else:summarize()


if __name__=='__main__':main()
