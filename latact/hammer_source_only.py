"""Hammer PPO with frozen H4 VAEs fitted exclusively on one source task's 25 demos."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import numpy as np
from latact.transfer import ROOT, sha, write_json, write_arrays
from latact.transfer_suite import read_plan, job_for
from latact.pen_chunk_transfer import shared_chunks
from latact.transfer_h4_all import ppo_command

GROUP = 'hammer_source_only_h4_v1'
PLAN = Path('experiments') / GROUP
SOURCES = ['pen', 'relocate', 'door']


def prepare():
    import torch
    from latact.action_reps import CVAE, VAERep, save_rep
    from latact.validate_mjx import source_hashes
    cfg = json.loads((ROOT / 'experiments/transfer_h4_all_v1/config.json').read_text())
    cfg.update(group=GROUP, targets=['hammer'], source_tasks=SOURCES, seeds=[0, 1, 2],
               horizon=4, shared_action_dim=24, source_trajectories=25,
               source_selection='20/5 source-only split selects duration; refit from same seeded initialization on all 25',
               checkpoint_selection='fixed_final_at_source_selected_duration',
               source_vae_steps=20000, source_lr_schedule_steps=20000,
               source_pool='All source windows; no 4000/1000 center subsampling',
               target_demo_budget=0, target_validation_used=False, policy_bc=False,
               policy_dimensions={'hammer': 16}, comparison='Pen vs Relocate vs Door source-only transfer into Hammer')
    base = ROOT / PLAN
    write_json(base / 'config.json', cfg, immutable=True)
    mapping = json.loads((ROOT / 'experiments/transfer_h4_all_v1/actuator_mapping.json').read_text())
    write_json(base / 'actuator_mapping.json', mapping, immutable=True)
    jobs, hashes = [], {}
    def add(kind, ident, out, dependencies=(), **details):
        j = dict(id=ident, kind=kind, out=out, dependencies=list(dependencies), **details)
        j['command'] = shlex.join(['python', '-m', 'latact.hammer_source_only',
                                   'ppo' if kind == 'ppo' else 'fit', '--job', ident, '--out', out])
        jobs.append(j)
        return j
    for source in SOURCES:
        raw = ROOT / f'data/{source}_human.npz'
        hashes[source] = sha(raw)
        with np.load(raw) as d:
            episodes = np.unique(d['episode'])
            assert len(episodes) == 25
            assert np.isfinite(d['actions']).all() and np.max(np.abs(d['actions'])) <= 1
            chunks = shared_chunks(d['actions'], d['episode'], mapping['tasks'][source]['indices'], 4)
            held = np.random.RandomState(0).permutation(episodes)[-5:]
            train = ~np.isin(d['episode'], held)
            assert set(d['episode'][train]).isdisjoint(held)
            dataset = f'data/{GROUP}/source_{source}.npz'
            write_arrays(ROOT / dataset, all_actions=chunks, episode=d['episode'],
                         selection_train=chunks[train], selection_val=chunks[~train])
        out = f'reps/{GROUP}/src_{source}'
        fit = add('source_vae', f'src_{source}', out, source=source, source_tasks=[source], seed=0,
                  dataset=dataset, dataset_sha256=sha(ROOT / dataset), raw_dataset_sha256=hashes[source],
                  refit_episodes=episodes.tolist(), selection_train_episodes=episodes[~np.isin(episodes, held)].tolist(),
                  selection_validation_episodes=held.tolist(), target_demo_budget=0)
        for seed in cfg['seeds']:
            add('ppo', f'ppo_src_{source}_s{seed}', f'runs_gpu/{GROUP}/ppo/hammer/src_{source}/std/s{seed}',
                [fit['id']], target='hammer', source=source, source_tasks=[source], seed=seed,
                representation=out + '/vae.pt', target_demo_budget=0, actor_checkpoint=None)
    assert len(jobs) == 12 and len({j['out'] for j in jobs}) == 12
    write_json(base / 'manifest.json', dict(group=GROUP, counts=dict(source_vae=3, ppo=9), jobs=jobs,
               original_demo_sha256=hashes, target_demos_used=False), immutable=True)
    write_json(base / 'ownership.json', dict(jobs={j['id']: 'fir' for j in jobs if j['kind'] == 'ppo'}), immutable=True)
    validation = ROOT / 'runs_gpu/transfer_h4_all_v1/validation/hammer.json'
    report = json.loads(validation.read_text())
    assert report['checks_passed'] and report['source_hashes'] == source_hashes()
    dest = ROOT / f'runs_gpu/{GROUP}/validation/hammer.json'
    dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(validation, dest)
    torch.manual_seed(0)
    core = ROOT / f'reps/{GROUP}/smoke_core/vae.pt'
    core.parent.mkdir(parents=True, exist_ok=True)
    if not core.exists(): save_rep(VAERep(CVAE(96, 0, 8, 256, 3), 'none', 4), core, random_smoke_only=True)
    files = ['latact/hammer_source_only.py', 'latact/train_reps.py', 'latact/action_reps.py', 'latact/ppo_jax.py',
             'latact/envs.py', 'latact/mjx_env.py', 'latact/demos.py', 'scripts/run_transfer_suite.py']
    write_json(base / 'source_hashes.json', {p: sha(ROOT / p) for p in files}, immutable=True)
    print(json.dumps(dict(source_vaes=3, ppo=9, source_fit_phases=6, target_demos=0)))


def fit(ident, out):
    import torch
    from latact.action_reps import save_rep
    from latact.train_reps import train_vae
    cfg, _, j = job_for(PLAN, ident, out)
    torch.set_num_threads(1)
    assert j['source'] in SOURCES and j['source_tasks'] == [j['source']] and 'hammer' not in j['source_tasks']
    assert sha(ROOT / j['dataset']) == j['dataset_sha256']
    directory = ROOT / out; directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'args.json', dict(config=cfg, job=j))
    with np.load(ROOT / j['dataset']) as d:
        split = lambda key: dict(a=d[key].copy(), cond=np.empty((len(d[key]), 0), np.float32))
        tr, va, all_data = split('selection_train'), split('selection_val'), split('all_actions')
        assert set(np.unique(d['episode'])) == set(j['refit_episodes']) and len(j['refit_episodes']) == 25
    options = dict(z_dim=8, beta=.001, cond_mode='none', device='cpu', seed=0, hidden=256,
                   layers=3, bs=256, lr=.001, chunk=4)
    selection = []
    def selection_trace(row):
        selection.append(row); write_json(directory / 'selection_learning.json', selection)
        print(json.dumps(dict(phase='source_validation_selection', **row)), flush=True)
    selected, meta = train_vae(tr, va, steps=20000, trace_callback=selection_trace, **options)
    updates = meta['best_update']
    save_rep(selected, directory / 'selection_vae.pt', **meta, source_tasks=j['source_tasks'], adapted_target=None,
             train_episodes=j['selection_train_episodes'], validation_episodes=j['selection_validation_episodes'])
    write_json(directory / 'selection_metrics.json', meta)
    trace = []
    def refit_trace(row):
        trace.append(row); write_json(directory / 'learning.json', trace)
        print(json.dumps(dict(phase='all_25_source_refit', **row)), flush=True)
    # Fresh initialization (same seed), not continued training from selection weights.
    rep, final = train_vae(all_data, None, steps=updates, checkpoint_selection='fixed_final',
                           lr_schedule_steps=20000, trace_callback=refit_trace, **options)
    score = trace[-1]['train_mse']
    final.update(source_selected_duration=updates, selection_max_updates=20000,
                 selection_checkpoint_sha256=sha(directory / 'selection_vae.pt'))
    save_rep(rep, directory / 'vae.pt', **final, source_tasks=j['source_tasks'], adapted_target=None,
             source=j['source'], train_episodes=j['refit_episodes'], refit_all_source_demos=True,
             target_demo_budget=0, recon_mse=score)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    write_json(directory / 'metrics.json', dict(**final, recon_mse=score, reconstruction_role='all_source_training_diagnostic',
               refit_episodes=j['refit_episodes'], source_tasks=j['source_tasks'], target_demo_budget=0,
               checkpoint_sha256=sha(directory / 'vae.pt')))


def ppo(ident, out, smoke=False):
    from latact.action_reps import HybridRep, load_rep, save_rep
    from latact.validate_mjx import source_hashes
    if smoke:
        cfg, m = read_plan(PLAN); j = next(j for j in m['jobs'] if j['kind'] == 'ppo')
        out = f'runs_gpu/{GROUP}/smoke/fir'
        core = f'reps/{GROUP}/smoke_core/vae.pt'
    else:
        cfg, _, j = job_for(PLAN, ident, out); core = j['representation']
    report = json.loads((ROOT / f'runs_gpu/{GROUP}/validation/hammer.json').read_text())
    assert report['checks_passed'] and report['source_hashes'] == source_hashes()
    shared = load_rep(ROOT / core)
    assert (shared.dim, shared.act_dim, shared.chunk, shared.cond_mode) == (8, 24, 4, 'none')
    if not smoke:
        assert shared.meta['refit_all_source_demos'] and len(shared.meta['train_episodes']) == 25
        assert shared.meta['source_tasks'] == [j['source']] and shared.meta['adapted_target'] is None
        assert shared.meta['target_demo_budget'] == 0 and shared.meta['checkpoint_selection'] == 'fixed_final'
    mapping = json.loads((ROOT / PLAN / 'actuator_mapping.json').read_text())['tasks']['hammer']
    rep = HybridRep(shared, mapping['native_dim'], mapping['indices'])
    assert (rep.dim, rep.act_dim, rep.chunk) == (16, 26, 4)
    directory = ROOT / out; directory.mkdir(parents=True, exist_ok=True)
    save_rep(rep, directory / 'representation.pt', source_tasks=j['source_tasks'], target='hammer',
             target_demo_budget=0, core_sha256=sha(ROOT / core), core_path=core)
    args = ppo_command(cfg, j, out, smoke=smoke)
    write_json(directory / 'launch.json', dict(job=j, command=args, core_sha256=sha(ROOT / core)))
    subprocess.run(args, cwd=ROOT, check=True)
    if smoke:
        import csv
        rows = list(csv.DictReader((directory / 'train.csv').open()))
        assert int(rows[-1]['step']) == 4096
        marker = ROOT / f'runs_gpu/{GROUP}/monitor/FIR_SMOKE_DONE'; marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text('Passed initial eval and two GPU PPO updates; H4 shared24 plus two native arm outputs.\n')


def summarize():
    import pandas as pd
    from latact.transfer_h4_results import efficiency
    _, manifest = read_plan(PLAN)
    out = ROOT / f'runs_gpu/{GROUP}/summary'; out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for j in manifest['jobs']:
        folder = ROOT / j['out']
        if j['kind'] != 'ppo' or not (folder / 'DONE').exists(): continue
        data = pd.read_csv(folder / 'train.csv').sort_values('step')
        rows.append(dict(source=j['source'], seed=j['seed'], late_success=data.eval_success.tail(3).mean(),
                         final_success=data.eval_success.iloc[-1], **efficiency(data.step, data.eval_success), run=j['out']))
        curves.extend(dict(source=j['source'], seed=j['seed'], step=int(r.step), success=float(r.eval_success)) for r in data.itertuples())
    pd.DataFrame(rows).to_csv(out / 'per_seed.csv', index=False)
    pd.DataFrame(curves).to_csv(out / 'learning_curves.csv', index=False)
    if rows:
        pd.DataFrame(rows).groupby('source').agg(mean=('late_success','mean'), sd=('late_success','std'),
            auc_mean=('auc','mean'), n=('seed','count')).to_csv(out / 'summary.csv')
    write_json(out / 'status.json', dict(planned_ppo=9, completed_ppo=len(rows),
               completed_source_vaes=sum((ROOT/j['out']/'DONE').exists() for j in manifest['jobs'] if j['kind']=='source_vae')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'fit', 'ppo', 'smoke', 'summarize'])
    p.add_argument('--job'); p.add_argument('--out')
    a = p.parse_args()
    if a.action != 'summarize':
        p.error('This all-demo-refit protocol is superseded. Use latact.hammer_source_bestval and its v2 plan.')
    if a.action == 'prepare': prepare()
    elif a.action == 'fit': fit(a.job, a.out)
    elif a.action == 'ppo': ppo(a.job, a.out)
    elif a.action == 'smoke': ppo(None, None, smoke=True)
    else: summarize()


if __name__ == '__main__': main()
