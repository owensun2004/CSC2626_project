"""Unconditional H4 shared-hand transfer, paired with the completed H1 study.

Reuse all thirty positive-budget Pen H4 policies; fit other-task priors and
target VAEs with the shared best-validation trainer. Every zero-demo model is
frozen before target PPO. Direct arm outputs are independent for each substep.
"""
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

from latact.transfer import ROOT, TASKS, sha, write_json, write_arrays, sampled_pool
from latact.transfer_suite import read_plan, job_for
from latact.pen_chunk_transfer import shared_chunks

GROUP = 'transfer_h4_all_v1'
PLAN = Path('experiments') / GROUP
H = 4


def command(action, ident, out):
    return shlex.join(['python', '-m', 'latact.transfer_h4_all', action, '--job', ident, '--out', out])


def verify_pen_policy(job):
    import torch
    from latact.action_reps import load_rep
    folder = ROOT / job['out']
    assert (folder / 'DONE').exists()
    a = json.loads((folder / 'args.json').read_text())
    expected = dict(task='pen', obs_mode='std', total_steps=50000000, num_envs=4096,
                    unroll=8, epochs=4, minibatches=32, lr=.0003, gamma=.99, lam=.95,
                    hidden='512,256,128', init_logstd=0., eval_every=1000000, eval_envs=256,
                    seed=job['seed'], repeat=1)
    assert all(a.get(k) == v for k, v in expected.items())
    assert not any(a.get(k) for k in ['bc_demos', 'bc_checkpoint', 'actor_checkpoint'])
    original, frozen = load_rep(ROOT / job['representation']), load_rep(ROOT / a['rep'])
    assert (frozen.dim, frozen.act_dim, frozen.cond_mode, frozen.chunk) == (8, 24, 'none', H)
    assert all(torch.equal(v, frozen.state_dict()[k]) for k, v in original.state_dict().items())
    import pandas as pd
    assert int(pd.read_csv(folder / 'train.csv').step.iloc[-1]) == 49938432
    return {str(p.relative_to(ROOT)): sha(p) for p in [folder / name for name in
            ['args.json', 'train.csv', 'initial_eval.json', 'best.pkl', 'last.pkl', 'representation.pt']]}


def prepare():
    import torch
    from latact.action_reps import CVAE, VAERep, load_rep, save_rep
    from latact.validate_mjx import source_hashes
    oldcfg, h1 = read_plan(Path('experiments/transfer_h1_all_v1'))
    _, pen = read_plan(Path('experiments/pen_chunk_transfer_v1'))
    cfg = dict(oldcfg, group=GROUP, targets=TASKS, horizon=H, physical_unroll=32,
               direct_arm_chunk='Four independent native arm commands per latent decision, time-major order',
               policy_dimensions={'pen': 8, 'relocate': 32, 'door': 24, 'hammer': 16},
               source_pool='Same H1 4000/1000 balanced window centers; chunk complete episodes before sampling',
               chunk_loss='Sum squared reconstruction error across 4*24 scalars; beta unchanged at .001',
               padding='Repeat the final action within its episode; never cross episodes or tasks',
               reused_pen='Thirty completed H4 positive-budget policies and their fitted VAEs; add six zero-demo policies',
               comparison='H1 vs H4 PPO learning curves by physical interactions, AUC and sustained 90% success',
               primary_outcome='Target-environment sample efficiency; offline VAE compute and data reported separately',
               control_steps=50000000, policy_bc=False)
    base = ROOT / PLAN
    write_json(base / 'config.json', cfg, immutable=True)
    mapping = json.loads((ROOT / 'experiments/transfer_h1_all_v1/actuator_mapping.json').read_text())
    write_json(base / 'actuator_mapping.json', mapping, immutable=True)
    assert h1['original_demo_sha256'] == pen['original_demo_sha256']
    for task, digest in h1['original_demo_sha256'].items():
        assert sha(ROOT / f'data/{task}_human.npz') == digest
    jobs, priors, reused, random = [], {}, [], {}

    def add(kind, ident, out, dependencies=(), **kw):
        j = dict(id=ident, kind=kind, out=out, dependencies=list(dependencies), horizon=H, **kw)
        j['command'] = command('ppo' if kind == 'ppo' else 'fit', ident, out)
        jobs.append(j)
        return j

    for target in TASKS:
        sources = [t for t in TASKS if t != target]
        arrays, episode_specs = {}, {}
        for split, count in [('train', 4000), ('val', 1000)]:
            actions, ids, eps = sampled_pool(ROOT, sources, split, count, cfg, mapping)
            expanded = np.empty((len(ids), H * 24), np.float32)
            assert not np.isin(ids[:, 0], TASKS.index(target)).any()
            for task in sources:
                at = np.flatnonzero(ids[:, 0] == TASKS.index(task))
                centers = ids[at, 1]
                with np.load(ROOT / f'data/{task}_human.npz') as d:
                    assert np.array_equal(d['episode'][centers], ids[at, 2])
                    chunks = shared_chunks(d['actions'], d['episode'], mapping['tasks'][task]['indices'], H)
                    expanded[at] = chunks[centers]
                    np.testing.assert_array_equal(expanded[at, :24], actions[at])
            arrays[split + '_actions'], arrays[split + '_provenance'] = expanded, ids
            episode_specs[split] = eps
        for task in sources:
            assert set(episode_specs['train'][task]['available_episodes']).isdisjoint(
                episode_specs['val'][task]['available_episodes'])
        if target == 'pen':
            previous = next(j for j in pen['jobs'] if j['id'] == 'source_H4')
            assert sha(ROOT / previous['dataset']) == previous['dataset_sha256']
            with np.load(ROOT / previous['dataset']) as d:
                assert all(np.array_equal(d[k], v) for k, v in arrays.items())
            core = previous['out'] + '/vae.pt'
            rep = load_rep(ROOT / core)
            assert (rep.dim, rep.act_dim, rep.cond_mode, rep.chunk) == (8, 24, 'none', H)
            assert set(rep.meta['source_tasks']) == set(sources)
            assert rep.meta['checkpoint_selection'] == 'best_validation_elbo'
            priors[target] = dict(path=core, sha256=sha(ROOT / core), dependencies=[], sources=sources,
                                  reused=True, dataset=previous['dataset'], dataset_sha256=previous['dataset_sha256'])
            continue
        # Verify first substep and sampled centers exactly reproduce the H1 source pool.
        previous_data = (h1['source_priors'][target].get('path', ''))
        if target == 'hammer':
            previous_data = 'data/transfer_suite_v1/src_relocate_pen_door.npz'
        else:
            previous_data = next(j['dataset'] for j in h1['jobs']
                                 if j['kind'] == 'source_vae' and j['target'] == target)
        with np.load(ROOT / previous_data) as d:
            for split in ['train', 'val']:
                np.testing.assert_array_equal(d[split + '_provenance'], arrays[split + '_provenance'])
                np.testing.assert_array_equal(d[split + '_actions'], arrays[split + '_actions'][:, :24])
        dataset = f'data/{GROUP}/source_for_{target}.npz'
        write_arrays(ROOT / dataset, **arrays)
        out = f'reps/{GROUP}/sources/for_{target}'
        j = add('source_vae', f'source_for_{target}', out, target=target, seed=0,
                source_tasks=sources, dataset=dataset, dataset_sha256=sha(ROOT / dataset),
                train=episode_specs['train'], validation=episode_specs['val'])
        priors[target] = dict(path=out + '/vae.pt', dependencies=[j['id']], sources=sources, reused=False)

    for seed in cfg['seeds']:
        core = f'reps/{GROUP}/random/s{seed}/vae.pt'
        torch.manual_seed(seed)
        r = VAERep(CVAE(H * 24, 0, 8, 256, 3), 'none', H).eval().requires_grad_(False)
        p = ROOT / core
        if p.exists():
            old = load_rep(p)
            assert all(torch.equal(v, old.state_dict()[k]) for k, v in r.state_dict().items())
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            save_rep(r, p, seed=seed, source_tasks=[], supervised_updates=0,
                     random_initialization_only=True, no_demo_normalization=True)
        random[str(seed)] = dict(path=core, sha256=sha(p), supervised_updates=0)

    for previous in pen['jobs']:
        if previous['kind'] != 'ppo' or previous['horizon'] != H:
            continue
        reused.append(dict(target='pen', method=previous['method'], budget=previous['budget'],
                           seed=previous['seed'], horizon=H, out=previous['out'],
                           files_sha256=verify_pen_policy(previous)))

    h1fits = {(j['target'], j['method'], j['budget'], j['seed']): j for j in h1['jobs'] if j['kind'] == 'adapt_vae'}
    # Seed-major ordering produces first comparisons on every task before filling later seeds.
    for seed in cfg['seeds']:
        for target in ['hammer', 'door', 'relocate', 'pen']:
            prior = priors[target]
            for budget in cfg['budgets']:
                if target == 'pen' and budget:
                    continue
                for method in cfg['methods']:
                    pretrained = method == 'vae_pretrained'
                    ident = f'{target}_{method}_n{budget}_s{seed}'
                    if budget:
                        previous = h1fits[(target, method, budget, seed)]
                        details = {k: previous[k] for k in ['episodes', 'validation_episodes', 'dataset',
                                   'dataset_sha256', 'validation_dataset', 'validation_sha256']}
                        out = f'reps/{GROUP}/adaptation/{target}/{method}/n{budget}/s{seed}'
                        j = add('adapt_vae', ident, out, prior['dependencies'] if pretrained else [],
                                target=target, method=method, budget=budget, seed=seed, **details,
                                initialization=prior['path'] if pretrained else None,
                                initialization_sha256=prior.get('sha256') if pretrained else None,
                                source_tasks=prior['sources'] if pretrained else [], h1_reference=previous['out'])
                        core, deps, digest = out + '/vae.pt', [j['id']], None
                    else:
                        entry = prior if pretrained else random[str(seed)]
                        core, deps, digest = entry['path'], entry.get('dependencies', []), entry.get('sha256')
                    out = f'runs_gpu/{GROUP}/demo_efficiency/{target}/{method}_n{budget}/std/s{seed}'
                    add('ppo', 'ppo_' + ident, out, deps, target=target, method=method, condition=method,
                        budget=budget, seed=seed, representation=core, representation_sha256=digest,
                        actor_checkpoint=None, physical_batch=131072, decision_batch=32768)

    counts = dict(Counter(j['kind'] for j in jobs))
    assert counts == dict(source_vae=3, adapt_vae=90, ppo=114), counts
    assert len(reused) == 30 and len({j['out'] for j in jobs}) == 207
    owners = {j['id']: ('local' if j['seed'] == 0 and
              (j['budget'] in [2, 8] or (j['budget'] == 0 and j['method'] == 'vae_scratch') or j['target'] == 'pen')
              else 'fir') for j in jobs if j['kind'] == 'ppo'}
    assert list(owners.values()).count('local') == 17
    manifest = dict(group=GROUP, counts=counts, total_training_jobs=207, jobs=jobs,
                    original_demo_sha256=h1['original_demo_sha256'], source_priors=priors, random_models=random,
                    reused_ppo=reused, total_result_ppo=144, paired_h1_plan='experiments/transfer_h1_all_v1')
    write_json(base / 'manifest.json', manifest, immutable=True)
    write_json(base / 'ownership.json', dict(jobs=owners), immutable=True)
    for name, is_ppo in [('supervised', False), ('ppo', True)]:
        text = '\n'.join(j['command'] for j in jobs if (j['kind'] == 'ppo') == is_ppo) + '\n'
        p = base / (name + '.txt')
        assert not p.exists() or p.read_text() == text
        p.write_text(text)
    for task in TASKS:
        source = ROOT / ('runs_gpu/transfer_pen_v1/validation/pen.json' if task == 'pen'
                         else f'runs_gpu/transfer_h1_all_v1/validation/{task}.json')
        report = json.loads(source.read_text())
        assert report['checks_passed'] and report['source_hashes'] == source_hashes()
        dest = ROOT / f'runs_gpu/{GROUP}/validation/{task}.json'
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    files = ['latact/transfer_h4_all.py', 'latact/pen_chunk_transfer.py', 'latact/train_reps.py',
             'latact/action_reps.py', 'latact/ppo_jax.py', 'latact/envs.py', 'latact/mjx_env.py',
             'latact/demos.py', 'scripts/run_transfer_suite.py']
    write_json(base / 'source_hashes.json', {p: sha(ROOT / p) for p in files}, immutable=True)
    print(json.dumps(dict(counts=counts, reused_ppo=30, local_ppo=17, fir_ppo=97)))


def fit(ident, out):
    import torch
    from latact.action_reps import load_rep, save_rep
    from latact.train_reps import train_vae, evaluate
    cfg, m, j = job_for(PLAN, ident, out)
    torch.set_num_threads(1)
    assert sha(ROOT / j['dataset']) == j['dataset_sha256']
    source, splits = j['kind'] == 'source_vae', []
    if source:
        assert j['target'] not in j['source_tasks']
        with np.load(ROOT / j['dataset']) as d:
            for key in ['train_actions', 'val_actions']:
                a = d[key]
                assert a.shape[1] == H * 24
                splits.append(dict(a=a, cond=np.empty((len(a), 0), np.float32)))
    else:
        assert len(j['episodes']) == j['budget'] and set(j['episodes']).isdisjoint(j['validation_episodes'])
        for key, digest, eps in [('dataset', 'dataset_sha256', 'episodes'),
                                 ('validation_dataset', 'validation_sha256', 'validation_episodes')]:
            assert sha(ROOT / j[key]) == j[digest]
            with np.load(ROOT / j[key]) as d:
                assert set(np.unique(d['episode'])) == set(j[eps])
                a = shared_chunks(d['shared_actions'], d['episode'], list(range(24)), H, rows=d['row'])
                splits.append(dict(a=a, cond=np.empty((len(a), 0), np.float32)))
    initial = None
    if j.get('initialization'):
        if j.get('initialization_sha256'):
            assert sha(ROOT / j['initialization']) == j['initialization_sha256']
        r = load_rep(ROOT / j['initialization'])
        assert (r.dim, r.act_dim, r.cond_mode, r.chunk) == (8, 24, 'none', H)
        assert set(r.meta['source_tasks']) == set(t for t in TASKS if t != j['target'])
        initial = r.vae
    directory = ROOT / out
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'args.json', dict(config=cfg, job=j,
               initialization_sha256=sha(ROOT / j['initialization']) if initial is not None else None))
    trace = []
    def record(row):
        trace.append(row)
        write_json(directory / 'learning.json', trace)
        print(json.dumps(row), flush=True)
    rep, extra = train_vae(*splits, 8, .001, 'none', 20000, 'cpu', seed=j['seed'],
                           hidden=256, layers=3, bs=256, lr=.001, chunk=H,
                           initial_vae=initial, trace_callback=record)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    torch.manual_seed(12345)
    score = evaluate(rep, splits[1]['a'], splits[1]['cond'], n_prior=256)
    save_rep(rep, directory / 'vae.pt', **extra, **score, source_tasks=j['source_tasks'],
             adapted_target=None if source else j['target'], budget=j.get('budget'), seed=j['seed'],
             train_episodes=j.get('episodes'), validation_episodes=j.get('validation_episodes'))
    write_json(directory / 'metrics.json', dict(**extra, **score, initial=trace[0],
               final_training_update=trace[-1], selected_validation_mse=score['recon_mse'],
               checkpoint_sha256=sha(directory / 'vae.pt'),
               heldout_role='source_validation' if source else 'target_validation_used_for_selection'))


def ppo_command(cfg, j, out, smoke=False):
    args = [sys.executable, '-m', 'latact.ppo_jax', '--task', j['target'], '--obs_mode', 'std',
            '--rep', out + '/representation.pt', '--seed', str(j['seed']),
            '--total_steps', str(4096 if smoke else cfg['total_steps']),
            '--num_envs', str(64 if smoke else cfg['num_envs']), '--unroll', '8',
            '--epochs', str(1 if smoke else cfg['epochs']), '--minibatches', str(4 if smoke else cfg['minibatches']),
            '--hidden', cfg['policy_hidden'], '--lr', '.0003', '--gamma', '.99', '--lam', '.95',
            '--clip', '.2', '--ent_coef', '0', '--init_logstd', '0',
            '--eval_every', str(cfg['eval_every']), '--eval_envs', str(8 if smoke else 256),
            '--eval_initial', '--out', out]
    if j['target'] != 'pen':
        args += ['--direct_init_logstd', str(math.log(cfg['direct_sigma']))]
    return args


def ppo(ident, out, smoke=False):
    from latact.action_reps import HybridRep, load_rep, save_rep
    from latact.validate_mjx import source_hashes
    cfg, m, j = job_for(PLAN, ident, None if smoke else out)
    if smoke:
        assert out.startswith(f'runs_gpu/{GROUP}/smoke/')
    validation = json.loads((ROOT / f'runs_gpu/{GROUP}/validation/{j["target"]}.json').read_text())
    assert validation['checks_passed'] and validation['source_hashes'] == source_hashes()
    if j.get('representation_sha256'):
        assert sha(ROOT / j['representation']) == j['representation_sha256']
    shared = load_rep(ROOT / j['representation'])
    assert (shared.dim, shared.act_dim, shared.cond_mode, shared.chunk) == (8, 24, 'none', H)
    if j['budget']:
        assert shared.meta['checkpoint_selection'] == 'best_validation_elbo' and shared.meta['adapted_target'] == j['target']
    elif j['method'] == 'vae_scratch':
        assert shared.meta['supervised_updates'] == 0 and shared.meta['random_initialization_only']
    else:
        assert set(shared.meta['source_tasks']) == set(t for t in TASKS if t != j['target'])
    mapping = json.loads((ROOT / PLAN / 'actuator_mapping.json').read_text())['tasks'][j['target']]
    rep = shared if j['target'] == 'pen' else HybridRep(shared, mapping['native_dim'], mapping['indices'])
    assert rep.dim == cfg['policy_dimensions'][j['target']] and rep.chunk == H
    d = ROOT / out
    d.mkdir(parents=True, exist_ok=True)
    save_rep(rep, d / 'representation.pt', target=j['target'], budget=j['budget'], seed=j['seed'],
             core_sha256=sha(ROOT / j['representation']), core_path=j['representation'])
    args = ppo_command(cfg, j, out, smoke)
    write_json(d / 'launch.json', dict(job=j, command=args, core_sha256=sha(ROOT / j['representation'])))
    subprocess.run(args, cwd=ROOT, check=True)


def summarize():
    from latact.transfer_h4_results import summarize as summarize_results
    summarize_results(PLAN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'fit', 'ppo', 'summarize'])
    parser.add_argument('--job')
    parser.add_argument('--out')
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    if a.action == 'prepare': prepare()
    elif a.action == 'fit': fit(a.job, a.out)
    elif a.action == 'ppo': ppo(a.job, a.out, a.smoke)
    else: summarize()


if __name__ == '__main__': main()
