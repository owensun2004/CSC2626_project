"""Hammer source-only H4 transfer using actual Owen-style best-validation VAEs."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import numpy as np
from latact.transfer import ROOT, sha, write_json
from latact.transfer_suite import read_plan, job_for
from latact.transfer_h4_all import ppo_command

GROUP = 'hammer_source_only_h4_bestval_v2'
PLAN = Path('experiments') / GROUP
SOURCES = ['pen', 'relocate', 'door']
OLD_PLAN = Path('experiments/hammer_source_only_h4_v1')


def verify_selected(source, path, job, history):
    """Audit the saved source-only checkpoint itself, including held-out MSE."""
    import torch
    from latact.action_reps import load_rep
    rep = load_rep(path)
    assert (rep.dim, rep.act_dim, rep.chunk, rep.cond_mode) == (8, 24, 4, 'none')
    assert rep.meta['checkpoint_selection'] == 'best_validation_elbo'
    assert rep.meta['training_updates'] == 20000
    assert rep.meta['source_tasks'] == [source] and rep.meta['adapted_target'] is None
    train, val = rep.meta['train_episodes'], rep.meta['validation_episodes']
    assert train == job['selection_train_episodes'] and val == job['selection_validation_episodes']
    assert len(train) == 20 and len(val) == 5 and set(train).isdisjoint(val)
    selected = min((r for r in history['learning_curve'] if r['validation_elbo'] is not None),
                   key=lambda r: r['validation_elbo'])
    assert selected['update'] == history['best_update'] == rep.meta['best_update']
    assert selected['validation_elbo'] == history['best_validation_elbo'] == rep.meta['best_validation_elbo']
    assert sha(ROOT / job['dataset']) == job['dataset_sha256']
    with np.load(ROOT / job['dataset']) as data:
        a = torch.tensor(data['selection_val'])
    c = torch.empty((len(a), 0))
    with torch.no_grad():
        mse = float(((rep.decode(rep.encode(a, c), c) - a)**2).mean())
    assert abs(mse - selected['validation_mse']) < 1e-6
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    return dict(checks_passed=True, source=source, checkpoint_sha256=sha(path), best_update=selected['update'],
                validation_elbo=selected['validation_elbo'], validation_mse=mse,
                train_episodes=train, validation_episodes=val, checkpoint_selection='best_validation_elbo',
                training_updates=20000, refit_after_selection=False)


def prepare():
    import torch
    from latact.validate_mjx import source_hashes
    torch.set_num_threads(1)
    oldcfg, old = read_plan(OLD_PLAN)
    cfg = {k: oldcfg[k] for k in ['total_steps','num_envs','epochs','minibatches','policy_hidden','direct_sigma','eval_every']}
    cfg.update(group=GROUP, target='hammer', sources=SOURCES, seeds=[0,1,2], horizon=4,
               conditioning='none', latent_dim=8, shared_action_dim=24, direct_arm_dim=2,
               vae_hidden=256, vae_layers=3, vae_beta=.001, vae_lr=.001, vae_batch_size=256,
               vae_weight_decay=.0001, vae_lr_schedule='cosine over 20000 updates', vae_training_updates=20000,
               source_train_demos=20, source_validation_demos=5, split_seed=0, representation_seed=0,
               checkpoint_selection='best_validation_elbo', refit_after_selection=False,
               reused_checkpoint='Exact saved source-validation selection checkpoint, not all-demo refit weights',
               target_demo_budget=0, policy_bc=False, latent_sigma=1., obs_mode='std',
               policy_dimension=16, physical_batch=131072)
    base = ROOT / PLAN
    write_json(base/'config.json', cfg, immutable=True)
    shutil.copy2(ROOT/OLD_PLAN/'actuator_mapping.json', base/'actuator_mapping.json')
    jobs, priors = [], {}
    for source in SOURCES:
        previous = next(j for j in old['jobs'] if j['kind']=='source_vae' and j['source']==source)
        origin = ROOT/previous['out']
        history = json.loads((origin/'selection_metrics.json').read_text())
        source_path = origin/'selection_vae.pt'
        assert sha(ROOT/f'data/{source}_human.npz') == previous['raw_dataset_sha256']
        report = verify_selected(source, source_path, previous, history)
        dest = ROOT/f'reps/{GROUP}/src_{source}'
        dest.mkdir(parents=True,exist_ok=True)
        if (dest/'vae.pt').exists(): assert sha(dest/'vae.pt')==sha(source_path)
        else: shutil.copy2(source_path,dest/'vae.pt')
        assert sha(dest/'vae.pt')==report['checkpoint_sha256']
        write_json(dest/'validation.json',report,immutable=True)
        write_json(dest/'metrics.json',history,immutable=True)
        prior = dict(path=str((dest/'vae.pt').relative_to(ROOT)), sha256=sha(dest/'vae.pt'),
                     original_checkpoint=str(source_path.relative_to(ROOT)),
                     selection_metrics=str((origin/'selection_metrics.json').relative_to(ROOT)),
                     selection_metrics_sha256=sha(origin/'selection_metrics.json'),
                     source_tasks=[source], **report)
        priors[source]=prior
        for seed in cfg['seeds']:
            ident=f'ppo_src_{source}_s{seed}'
            out=f'runs_gpu/{GROUP}/ppo/hammer/src_{source}/std/s{seed}'
            jobs.append(dict(id=ident,kind='ppo',out=out,dependencies=[],source=source,source_tasks=[source],
                  target='hammer',seed=seed,target_demo_budget=0,representation=prior['path'],
                  representation_sha256=prior['sha256'],checkpoint_selection='best_validation_elbo',
                  source_best_update=prior['best_update'],actor_checkpoint=None,
                  command=shlex.join(['python','-m','latact.hammer_source_bestval','ppo','--job',ident,'--out',out])))
    write_json(base/'manifest.json',dict(group=GROUP,counts=dict(ppo=9),jobs=jobs,source_priors=priors,
               reused_best_validation_vaes=3,new_vae_fits=0,target_demos_used=False,
               supersedes='hammer_source_only_h4_v1'),immutable=True)
    write_json(base/'ownership.json',dict(jobs={j['id']:'local' for j in jobs}),immutable=True)
    source=ROOT/'runs_gpu/transfer_h4_all_v1/validation/hammer.json'
    report=json.loads(source.read_text());assert report['checks_passed'] and report['source_hashes']==source_hashes()
    dest=ROOT/f'runs_gpu/{GROUP}/validation/hammer.json';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    files=['latact/hammer_source_bestval.py','latact/train_reps.py','latact/ppo_jax.py','latact/action_reps.py',
           'latact/envs.py','latact/mjx_env.py','latact/demos.py','scripts/run_transfer_suite.py']
    write_json(base/'source_hashes.json',{f:sha(ROOT/f) for f in files},immutable=True)
    print(json.dumps(dict(reused_actual_best_validation_vaes=3,fresh_ppo=9,refit_after_selection=False)))


def ppo(ident,out):
    from latact.action_reps import HybridRep,load_rep,save_rep
    from latact.validate_mjx import source_hashes
    cfg,m,j=job_for(PLAN,ident,out)
    validation=json.loads((ROOT/f'runs_gpu/{GROUP}/validation/hammer.json').read_text())
    assert validation['checks_passed'] and validation['source_hashes']==source_hashes()
    assert sha(ROOT/j['representation'])==j['representation_sha256']
    core=load_rep(ROOT/j['representation'])
    assert core.meta['checkpoint_selection']=='best_validation_elbo' and core.meta['training_updates']==20000
    assert core.meta['best_update']==j['source_best_update'] and core.meta['source_tasks']==[j['source']]
    assert len(core.meta['train_episodes'])==20 and len(core.meta['validation_episodes'])==5
    assert set(core.meta['train_episodes']).isdisjoint(core.meta['validation_episodes'])
    assert core.meta['adapted_target'] is None and j['target_demo_budget']==0
    mapping=json.loads((ROOT/PLAN/'actuator_mapping.json').read_text())['tasks']['hammer']
    rep=HybridRep(core,26,mapping['indices'])
    assert (rep.dim,rep.act_dim,rep.chunk)==(16,26,4)
    directory=ROOT/out;directory.mkdir(parents=True,exist_ok=True)
    save_rep(rep,directory/'representation.pt',source_tasks=[j['source']],target='hammer',target_demo_budget=0,
             core_sha256=sha(ROOT/j['representation']),core_path=j['representation'],
             checkpoint_selection='best_validation_elbo',refit_after_selection=False)
    args=ppo_command(cfg,j,out)
    write_json(directory/'launch.json',dict(job=j,command=args,core_sha256=sha(ROOT/j['representation'])))
    subprocess.run(args,cwd=ROOT,check=True)


def summarize():
    import pandas as pd
    from latact.transfer_h4_results import efficiency
    _,manifest=read_plan(PLAN)
    out=ROOT/f'runs_gpu/{GROUP}/summary';out.mkdir(parents=True,exist_ok=True)
    rows,curves=[],[]
    for j in manifest['jobs']:
        d=ROOT/j['out']
        if not (d/'DONE').exists():continue
        data=pd.read_csv(d/'train.csv').sort_values('step')
        rows.append(dict(source=j['source'],seed=j['seed'],late_success=data.eval_success.tail(3).mean(),
                         final_success=data.eval_success.iloc[-1],**efficiency(data.step,data.eval_success),run=j['out']))
        curves.extend(dict(source=j['source'],seed=j['seed'],step=int(r.step),success=float(r.eval_success)) for r in data.itertuples())
    pd.DataFrame(rows).to_csv(out/'per_seed.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'learning_curves.csv',index=False)
    if rows:
        pd.DataFrame(rows).groupby('source').agg(mean=('late_success','mean'),sd=('late_success','std'),
             auc_mean=('auc','mean'),n=('seed','count')).to_csv(out/'summary.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','ppo','summarize']);p.add_argument('--job');p.add_argument('--out')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='ppo':ppo(a.job,a.out)
    else:summarize()


if __name__=='__main__':main()
