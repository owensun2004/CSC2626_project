"""Pen-only correction: shared VAE training and validation-selected frozen decoders.

The five former test episodes are explicitly validation data in this study.
The immutable v1 outputs remain fixed-final historical results. BC is reused.
"""
import argparse
import json
from pathlib import Path
import shlex

import numpy as np

from latact.transfer import ROOT, sha, write_json
from latact.transfer_suite import read_plan, job_for, ppo

GROUP = 'pen_vae_selection_v1'
PLAN = Path('experiments') / GROUP


def command(action, job, out):
    return shlex.join(['python', '-m', 'latact.pen_vae_selection', action,
                      '--job', job, '--out', out])


def prepare():
    import shutil
    from latact.validate_mjx import source_hashes
    old_cfg, old = read_plan()
    cfg = dict(old_cfg, group=GROUP, targets=['pen'],
               checkpoint_selection='best_validation_elbo',
               validation_cadence='updates 1, 251, 501, ..., 19751, 20000 (shared Owen trainer)',
               heldout_role='target_validation_used_for_checkpoint_selection',
               independent_reconstruction_test=False, target_test_selects_checkpoint=None,
               training_demo_budget_excludes_validation=True,
               methods=['vae_scratch', 'vae_pretrained'],
               trainer='latact.train_reps.train_vae',
               comparison='historical fixed-final VAE/PPO and unchanged BC results in transfer_suite_v1')
    cfg['trace_updates']=[0,*range(1,cfg['adaptation_steps'],250),cfg['adaptation_steps']]
    base = ROOT / PLAN
    write_json(base/'config.json', cfg, immutable=True)
    for name in ['actuator_mapping.json', 'joint_interface.json']:
        write_json(base/name, json.loads((ROOT/'experiments/transfer_suite_v1'/name).read_text()), immutable=True)
    jobs = []
    reused = []
    for previous in old['jobs']:
        if previous['kind'] != 'adapt_vae' or previous['target'] != 'pen':
            continue
        assert (ROOT/previous['out']/'DONE').exists()
        job = {k:v for k,v in previous.items() if k not in
               ['command', 'out', 'test_dataset', 'test_sha256', 'held_out_episodes']}
        assert not job['dependencies']
        job.update(out=previous['out'].replace('transfer_suite_v1', GROUP),
                   validation_dataset=previous['test_dataset'], validation_sha256=previous['test_sha256'],
                   validation_episodes=previous['held_out_episodes'],
                   initialization_sha256=sha(ROOT/job['initialization']) if job['initialization'] else None,
                   historical_out=previous['out'])
        assert set(job['episodes']).isdisjoint(job['validation_episodes'])
        for key, checksum in [('dataset', 'dataset_sha256'), ('validation_dataset', 'validation_sha256')]:
            assert sha(ROOT/job[key]) == job[checksum]
        job['command'] = command('fit', job['id'], job['out'])
        jobs.append(job)
        policy = next(j for j in old['jobs'] if j['id'] == 'ppo_' + job['id'])
        policy = dict(policy, out=policy['out'].replace('transfer_suite_v1', GROUP),
                      representation=job['out']+'/vae.pt', historical_out=policy['out'])
        policy['command'] = command('ppo', policy['id'], policy['out'])
        jobs.append(policy)
    for job in old['jobs']:
        if job['kind']=='ppo' and job['target']=='pen' and job['condition'].startswith('bc_'):
            assert (ROOT/job['out']/'DONE').exists()
            reused.append(dict(id=job['id'],out=job['out'],train_sha256=sha(ROOT/job['out']/'train.csv')))
    assert len(jobs)==60 and len(reused)==30
    manifest=dict(group=GROUP, config=str(PLAN/'config.json'), counts=dict(adapt_vae=30, ppo=30),
                  total_training_jobs=60, original_demo_sha256=old['original_demo_sha256'],
                  reused_bc=reused, jobs=jobs)
    write_json(base/'manifest.json', manifest, immutable=True)
    # One seed per budget/method locally, remaining seeds on Fir. Fixed ownership.
    owners={j['id']:('local' if j['seed']==0 else 'fir') for j in jobs if j['kind']=='ppo'}
    write_json(base/'ownership.json',dict(jobs=owners),immutable=True)
    for name, kind in [('supervised','adapt_vae'), ('ppo','ppo')]:
        text='\n'.join(j['command'] for j in jobs if j['kind']==kind)+'\n'
        path=base/(name+'.txt')
        assert not path.exists() or path.read_text()==text
        path.write_text(text)
    report=ROOT/'runs_gpu/transfer_pen_v1/validation/pen.json'
    validation=json.loads(report.read_text())
    assert validation['checks_passed'] and validation['source_hashes']==source_hashes()
    destination=ROOT/'runs_gpu'/GROUP/'validation/pen.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(report,destination)
    files=['latact/train_reps.py','latact/pen_vae_selection.py','latact/transfer_suite.py',
           'latact/action_reps.py','latact/ppo_jax.py','latact/mjx_env.py','latact/envs.py',
           'latact/demos.py','latact/policy_transfer.py','scripts/run_transfer_suite.py']
    write_json(base/'source_hashes.json',{p:sha(ROOT/p) for p in files},immutable=True)
    print(json.dumps(dict(new_vae_fits=30,new_ppo_runs=30,reused_bc=30,local_ppo=10,fir_ppo=20)))


def fit(ident, out):
    import torch
    from latact.action_reps import load_rep, save_rep
    from latact.train_reps import train_vae, evaluate
    cfg, manifest, job=job_for(PLAN,ident,out)
    assert job['kind']=='adapt_vae' and job['target']=='pen'
    assert cfg['checkpoint_selection']=='best_validation_elbo'
    assert sha(ROOT/'data/pen_human.npz')==manifest['original_demo_sha256']['pen']
    splits=[]
    for key,checksum,episodes in [('dataset','dataset_sha256','episodes'),
                                  ('validation_dataset','validation_sha256','validation_episodes')]:
        assert sha(ROOT/job[key])==job[checksum]
        with np.load(ROOT/job[key]) as d:
            assert set(np.unique(d['episode']).tolist())==set(job[episodes])
            actions=d['shared_actions'].copy()
            splits.append(dict(a=actions,cond=np.empty((len(actions),0),np.float32)))
    assert len(job['episodes'])==job['budget']
    assert set(job['episodes']).isdisjoint(job['validation_episodes'])
    initial=None
    if job['initialization']:
        assert sha(ROOT/job['initialization'])==job['initialization_sha256']
        rep=load_rep(ROOT/job['initialization'])
        assert (rep.dim,rep.act_dim,rep.cond_mode)==(8,24,'none')
        assert set(rep.meta['source_tasks'])=={'relocate','door','hammer'}
        initial=rep.vae
    torch.set_num_threads(1)
    folder=ROOT/out;folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'args.json',dict(config=cfg,job=job))
    trace=[]
    def record(row):
        trace.append(row);write_json(folder/'learning.json',trace)
        print(json.dumps(row),flush=True)
    rep,extra=train_vae(*splits,cfg['latent_dim'],cfg['beta'],'none',cfg['adaptation_steps'],'cpu',
                        seed=job['seed'],hidden=cfg['hidden'],layers=cfg['layers'],
                        bs=cfg['batch_size'],lr=cfg['lr'],initial_vae=initial,trace_callback=record)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    torch.manual_seed(12345)
    score=evaluate(rep,splits[1]['a'],splits[1]['cond'],n_prior=256)
    with torch.no_grad():
        a=torch.as_tensor(splits[0]['a']);c=torch.as_tensor(splits[0]['cond'])
        train_mse=float(((rep.decode(rep.encode(a,c),c)-a)**2).mean())
    metadata=dict(**extra,source_tasks=job['source_tasks'],adapted_target='pen',budget=job['budget'],
                  seed=job['seed'],train_episodes=job['episodes'],validation_episodes=job['validation_episodes'],
                  initialization_sha256=job['initialization_sha256'],
                  validation_role=cfg['heldout_role'],independent_reconstruction_test=False)
    save_rep(rep,folder/'vae.pt',**metadata)
    write_json(folder/'metrics.json',dict(**extra,**score,selected_train_mse=train_mse,
        selected_validation_mse=score['recon_mse'],initial=trace[0],final_training_update=trace[-1],
        heldout_role=cfg['heldout_role'],independent_reconstruction_test=False,
        checkpoint_sha256=sha(folder/'vae.pt')))


def summarize():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg,manifest=read_plan(PLAN)
    folder=ROOT/'runs_gpu'/GROUP/'summary';folder.mkdir(parents=True,exist_ok=True)
    fits=[];traces=[];policies=[];curves=[]
    for job in manifest['jobs']:
        d=ROOT/job['out'];meta={k:job[k] for k in ['budget','seed']}
        meta['method']=job['method'] if job['kind']=='adapt_vae' else job['condition']
        if job['kind']=='adapt_vae':
            if not (d/'DONE').exists():continue
            m=json.loads((d/'metrics.json').read_text())
            old=json.loads((ROOT/job['historical_out']/'metrics.json').read_text())
            fits.append(dict(**meta,validation_mse=m['recon_mse'],train_mse=m['selected_train_mse'],
                best_update=m['best_update'],best_validation_elbo=m['best_validation_elbo'],
                legacy_final_heldout_mse=old['final']['heldout_mse']))
            traces.extend(dict(**meta,**row) for row in m['learning_curve'])
        elif (d/'DONE').exists():
            a=pd.read_csv(d/'train.csv')
            policies.append(dict(**meta,late_success=float(a.eval_success.tail(3).mean()),
                final_success=float(a.eval_success.iloc[-1]),steps=int(a.step.iloc[-1])))
            curves.extend(dict(**meta,step=int(r.step),success=float(r.eval_success)) for r in a.itertuples())
    for reuse in manifest['reused_bc']:
        assert sha(ROOT/reuse['out']/'train.csv')==reuse['train_sha256']
        method,budget=reuse['id'].split('pen_',1)[1].rsplit('_n',1)
        budget,seed=map(int,budget.split('_s'))
        a=pd.read_csv(ROOT/reuse['out']/'train.csv')
        policies.append(dict(method=method,budget=budget,seed=seed,late_success=float(a.eval_success.tail(3).mean()),
            final_success=float(a.eval_success.iloc[-1]),steps=int(a.step.iloc[-1]),reused=True))
    for name,rows in [('vae_per_seed',fits),('vae_learning',traces),('rl_per_seed',policies),('rl_learning',curves)]:
        pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)
    if fits:
        df=pd.DataFrame(fits);df.groupby(['method','budget']).agg(
            validation_mse_mean=('validation_mse','mean'),validation_mse_sd=('validation_mse','std'),
            best_update_median=('best_update','median'),n=('seed','count')).reset_index().to_csv(folder/'vae_summary.csv',index=False)
        fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained')
        data=pd.DataFrame(traces)
        for col,budget in enumerate(cfg['budgets']):
            for method,color in [('vae_scratch','C0'),('vae_pretrained','C1')]:
                selected=data[(data.budget==budget)&(data.method==method)&(data['update']>0)]
                if selected.empty:continue
                for ax,metric in zip(axes[:,col],['validation_mse','train_mse']):
                    g=selected.groupby('update')[metric].agg(['mean','std']).reset_index()
                    x=g['update'].to_numpy();y=g['mean'].to_numpy();sd=g['std'].fillna(0).to_numpy()
                    ax.plot(x,y,label=method.removeprefix('vae_'),color=color)
                    ax.fill_between(x,np.maximum(0,y-sd),y+sd,color=color,alpha=.15)
                    ax.set(xscale='log',xlabel='Supervised updates',ylabel=metric,title=f'{budget} training demos')
                    ax.grid(alpha=.2)
            axes[0,col].legend(fontsize=8)
        fig.suptitle('Pen VAE: full training trajectories; PPO uses the lowest validation-ELBO checkpoint')
        fig.savefig(folder/'vae_learning.png',dpi=150);plt.close(fig)
    if policies:
        pd.DataFrame(policies).groupby(['method','budget']).agg(late_success_mean=('late_success','mean'),
            late_success_sd=('late_success','std'),n=('seed','count')).reset_index().to_csv(folder/'rl_summary.csv',index=False)
    print(json.dumps(dict(vae_completed=len(fits),new_ppo_completed=sum(j['kind']=='ppo' and (ROOT/j['out']/'DONE').exists() for j in manifest['jobs']))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','fit','ppo','summarize'])
    p.add_argument('--job');p.add_argument('--out');p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='fit':fit(a.job,a.out)
    elif a.action=='ppo':ppo(PLAN,a.job,a.out,smoke=a.smoke)
    else:summarize()


if __name__=='__main__':main()
