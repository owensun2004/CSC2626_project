"""H4 unconditional native-action VAE ablation for Door and Hammer.

PPO emits only eight latents. All native arm and hand commands are decoded.
Source actions are aligned by actuator name in physical control units; missing
actuators have zero encoder inputs and zero reconstruction-loss weights.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import numpy as np

from latact.transfer import ROOT, TASKS, sha, write_json, write_arrays
from latact.transfer_suite import read_plan, job_for
from latact.transfer_h4_all import ppo_command as shared_ppo_command

GROUP = 'transfer_h4_native_v1'
PLAN = Path('experiments') / GROUP
H = 4
TARGETS = ['hammer', 'door']
REFERENCE = Path('experiments/transfer_h4_all_v1')


def native_chunks(actions, episodes, rows=None):
    from latact.train_reps import chunkify
    if len(actions) != len(episodes) or not np.isfinite(actions).all():
        raise ValueError('Invalid action/episode arrays')
    for ep in np.unique(episodes):
        at = np.flatnonzero(episodes == ep)
        if not np.array_equal(at, np.arange(at[0], at[-1]+1)):
            raise ValueError('Episode rows are interleaved')
        if rows is not None and np.any(np.diff(rows[at]) != 1):
            raise ValueError('Chunks require consecutive frames within each episode')
    return chunkify(dict(a=np.asarray(actions, np.float32), episode=episodes), H)['a']


def native_mapping():
    import mujoco
    from latact.envs import make_env
    result = {}
    for task in TASKS:
        env = make_env(task)
        try:
            m = env.unwrapped.model
            result[task] = dict(names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                                       for i in range(m.nu)],
                                ctrlrange=m.actuator_ctrlrange.tolist(), gear=m.actuator_gear.tolist())
        finally:
            env.close()
    return result


def align_actions(actions, source, target):
    """Return native-target normalized actions, observation mask, clip counts.

    Same actuator names can have different physical ranges across tasks. Convert
    through the physical control units and clip to the target's legal range.
    Missing actuators are absent observations, never zero-action supervision.
    """
    n, width = len(actions), len(target['names'])
    aligned, mask = np.zeros((n, width), np.float32), np.zeros((n, width), np.float32)
    clipped = np.zeros(width, np.int64)
    for dest, name in enumerate(target['names']):
        if name not in source['names']:
            continue
        src = source['names'].index(name)
        np.testing.assert_array_equal(source['gear'][src], target['gear'][dest])
        slo, shi = source['ctrlrange'][src]
        tlo, thi = target['ctrlrange'][dest]
        if (slo, shi) == (tlo, thi):
            value = actions[:, src]
        else:
            physical = (slo + shi) / 2 + actions[:, src] * (shi - slo) / 2
            value = (physical - (tlo + thi) / 2) / ((thi - tlo) / 2)
        clipped[dest] = np.count_nonzero(np.abs(value) > 1)
        aligned[:, dest], mask[:, dest] = np.clip(value, -1, 1), 1
    return aligned, mask, clipped


def command(action, ident, out):
    return shlex.join(['python', '-m', 'latact.transfer_h4_native', action, '--job', ident, '--out', out])


def prepare():
    import torch
    from latact.action_reps import CVAE, VAERep, load_rep, save_rep
    from latact.validate_mjx import source_hashes
    oldcfg, old = read_plan(REFERENCE)
    mapping = native_mapping()
    cfg = dict(oldcfg, group=GROUP, targets=TARGETS, action_interface='all_native_decoded',
               policy_dimensions={t: 8 for t in TARGETS}, extra_arm_actions='Decoded jointly by the VAE',
               source_pool='Same 4000/1000 balanced source window centers as shared-24 H4',
               source_action_alignment='Actuator names; convert via physical ctrlrange, clip to target range',
               source_missing_actions='Zero encoder input; excluded from reconstruction loss and MSE',
               source_loss='Sum squared error on observed native controls plus .001 KL; no dimension rescaling',
               target_loss='Sum squared error on all 4*native_dim controls plus .001 KL',
               primary_outcome='PPO sample efficiency vs existing shared-24 VAE + direct arms at matched physical steps',
               interpretation='Joint decoder and latent-only exploration change together; source arm pretraining is additional information',
               architecture_control='Scratch arm uses only target demos, avoiding source-arm-pretraining confound')
    for key in ['direct_arm_chunk', 'reused_pen', 'shared_action_dim', 'direct_sigma', 'source_bc_inputs',
                'target_bc_inputs', 'source_bc_steps', 'source_bc_batch_size', 'chunk_loss']:
        cfg.pop(key, None)
    base = ROOT / PLAN
    write_json(base / 'config.json', cfg, immutable=True)
    write_json(base / 'actuator_mapping.json', mapping, immutable=True)
    for task, digest in old['original_demo_sha256'].items():
        assert sha(ROOT / f'data/{task}_human.npz') == digest
    jobs, priors, random, coverage = [], {}, {}, {}
    def add(kind, ident, out, dependencies=(), **details):
        j = dict(id=ident, kind=kind, out=out, dependencies=list(dependencies), horizon=H, **details)
        j['command'] = command('ppo' if kind == 'ppo' else 'fit', ident, out)
        jobs.append(j)
        return j
    for target in TARGETS:
        source_job = next(j for j in old['jobs'] if j['kind'] == 'source_vae' and j['target'] == target)
        assert sha(ROOT / source_job['dataset']) == source_job['dataset_sha256']
        arrays, coverage[target] = {}, {}
        with np.load(ROOT / source_job['dataset']) as prior_data:
            for split in ['train', 'val']:
                ids = prior_data[split + '_provenance']
                width = len(mapping[target]['names'])
                actions = np.empty((len(ids), H * width), np.float32)
                masks = np.empty_like(actions)
                stats = {}
                for source in source_job['source_tasks']:
                    assert source != target
                    at = np.flatnonzero(ids[:, 0] == TASKS.index(source))
                    centers = ids[at, 1]
                    with np.load(ROOT / f'data/{source}_human.npz') as d:
                        np.testing.assert_array_equal(d['episode'][centers], ids[at, 2])
                        a, mask, _ = align_actions(d['actions'], mapping[source], mapping[target])
                        chunks = native_chunks(a, d['episode'])
                        actions[at] = chunks[centers]
                        masks[at] = native_chunks(mask, d['episode'])[centers]
                        # Shared hand commands must be exactly those in the paired old source pool.
                        hand = [mapping[target]['names'].index(name) for name in
                                json.loads((ROOT / REFERENCE / 'actuator_mapping.json').read_text())['canonical_actuators']]
                        np.testing.assert_array_equal(actions[at].reshape(-1, H, width)[:, :, hand].reshape(len(at), -1),
                                                      prior_data[split + '_actions'][at])
                        _, _, clips = align_actions(d['actions'][centers], mapping[source], mapping[target])
                        stats[source] = dict(centers=len(at), observed_actuators=mask[0].astype(int).tolist(),
                                             clipped_center_commands=clips.tolist())
                assert np.all(masks.sum(0) > 0), 'Every target actuator needs some source supervision'
                arrays[split + '_actions'], arrays[split + '_mask'] = actions, masks
                arrays[split + '_provenance'] = ids.copy()
                coverage[target][split] = stats
        dataset = f'data/{GROUP}/source_for_{target}.npz'
        write_arrays(ROOT / dataset, **arrays)
        out = f'reps/{GROUP}/sources/for_{target}'
        j = add('source_vae', f'source_for_{target}', out, target=target, seed=0,
                source_tasks=source_job['source_tasks'], dataset=dataset, dataset_sha256=sha(ROOT / dataset))
        priors[target] = dict(path=out + '/vae.pt', dependencies=[j['id']], sources=j['source_tasks'])
        random[target] = {}
        for seed in cfg['seeds']:
            path = f'reps/{GROUP}/random/{target}/s{seed}/vae.pt'
            torch.manual_seed(seed)
            rep = VAERep(CVAE(H * width, 0, 8, 256, 3), 'none', H).eval().requires_grad_(False)
            if (ROOT / path).exists():
                stored = load_rep(ROOT / path)
                assert all(torch.equal(v, stored.state_dict()[k]) for k, v in rep.state_dict().items())
            else:
                (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
                save_rep(rep, ROOT / path, seed=seed, source_tasks=[], supervised_updates=0,
                         random_initialization_only=True, no_demo_normalization=True)
            random[target][str(seed)] = dict(path=path, sha256=sha(ROOT / path))
    fits = {j['id']: j for j in old['jobs'] if j['kind'] == 'adapt_vae'}
    for previous in old['jobs']:
        if previous['kind'] != 'ppo' or previous['target'] not in TARGETS:
            continue
        target, budget, seed, method = (previous[k] for k in ['target', 'budget', 'seed', 'method'])
        pretrained = method == 'vae_pretrained'
        ident = f'{target}_{method}_n{budget}_s{seed}'
        prior = priors[target]
        if budget:
            oldfit = fits[ident]
            # Recover native actions using the exact original row indices; never re-sample demos.
            datasets = {}
            for key, digest, epskey in [('dataset', 'dataset_sha256', 'episodes'),
                                        ('validation_dataset', 'validation_sha256', 'validation_episodes')]:
                assert sha(ROOT / oldfit[key]) == oldfit[digest]
                with np.load(ROOT / oldfit[key]) as selected, np.load(ROOT / f'data/{target}_human.npz') as raw:
                    row = selected['row']
                    np.testing.assert_array_equal(raw['episode'][row], selected['episode'])
                    hand = [mapping[target]['names'].index(name) for name in
                            json.loads((ROOT / REFERENCE / 'actuator_mapping.json').read_text())['canonical_actuators']]
                    np.testing.assert_array_equal(raw['actions'][row][:, hand], selected['shared_actions'])
                    a = native_chunks(raw['actions'][row], selected['episode'], row)
                    assert set(np.unique(selected['episode'])) == set(oldfit[epskey])
                    path = f'data/{GROUP}/{target}_n{budget}_s{seed}_{key}.npz'
                    write_arrays(ROOT / path, actions=a, episode=selected['episode'], row=row)
                    datasets[key], datasets[digest] = path, sha(ROOT / path)
            out = f'reps/{GROUP}/adaptation/{target}/{method}/n{budget}/s{seed}'
            j = add('adapt_vae', ident, out, prior['dependencies'] if pretrained else [],
                    target=target, method=method, budget=budget, seed=seed, **datasets,
                    episodes=oldfit['episodes'], validation_episodes=oldfit['validation_episodes'],
                    initialization=prior['path'] if pretrained else None,
                    source_tasks=prior['sources'] if pretrained else [], paired_shared_rep=oldfit['out'])
            core, deps, digest = out + '/vae.pt', [j['id']], None
        else:
            entry = prior if pretrained else random[target][str(seed)]
            core, deps, digest = entry['path'], entry.get('dependencies', []), entry.get('sha256')
        out = f'runs_gpu/{GROUP}/demo_efficiency/{target}/{method}_n{budget}/std/s{seed}'
        add('ppo', 'ppo_' + ident, out, deps, target=target, method=method, budget=budget, seed=seed,
            representation=core, representation_sha256=digest, actor_checkpoint=None,
            physical_batch=131072, decision_batch=32768, paired_shared_run=previous['out'])
    counts = dict(Counter(j['kind'] for j in jobs))
    assert counts == dict(source_vae=2, adapt_vae=60, ppo=72)
    owners = {j['id']: ('local' if j['seed'] == 0 and j['budget'] in [0, 2, 8] else 'fir')
              for j in jobs if j['kind'] == 'ppo'}
    write_json(base / 'source_coverage.json', coverage, immutable=True)
    write_json(base / 'manifest.json', dict(group=GROUP, counts=counts, jobs=jobs, total_training_jobs=len(jobs),
               source_priors=priors, random_models=random, original_demo_sha256=old['original_demo_sha256'],
               paired_plan=str(REFERENCE)), immutable=True)
    write_json(base / 'ownership.json', dict(jobs=owners), immutable=True)
    for mode in ['supervised', 'ppo']:
        (base / (mode + '.txt')).write_text('\n'.join(j['command'] for j in jobs if
                                             (j['kind'] == 'ppo') == (mode == 'ppo')) + '\n')
    for target in TARGETS:
        source = ROOT / f'runs_gpu/transfer_h4_all_v1/validation/{target}.json'
        report = json.loads(source.read_text())
        assert report['checks_passed'] and report['source_hashes'] == source_hashes()
        dest = ROOT / f'runs_gpu/{GROUP}/validation/{target}.json'
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    files = ['latact/transfer_h4_native.py', 'latact/train_reps.py', 'latact/action_reps.py',
             'latact/ppo_jax.py', 'latact/envs.py', 'latact/mjx_env.py', 'latact/demos.py',
             'scripts/run_transfer_suite.py']
    write_json(base / 'source_hashes.json', {p: sha(ROOT / p) for p in files}, immutable=True)
    print(json.dumps(dict(counts=counts, local_ppo=list(owners.values()).count('local'), fir_ppo=list(owners.values()).count('fir'))))


def fit(ident, out):
    import torch
    from latact.action_reps import load_rep, save_rep
    from latact.train_reps import train_vae, evaluate
    cfg, manifest, j = job_for(PLAN, ident, out)
    torch.set_num_threads(1)
    assert sha(ROOT / j['dataset']) == j['dataset_sha256']
    splits = []
    source = j['kind'] == 'source_vae'
    if source:
        with np.load(ROOT / j['dataset']) as d:
            for split in ['train', 'val']:
                a = d[split + '_actions']
                splits.append(dict(a=a, mask=d[split + '_mask'], cond=np.empty((len(a), 0), np.float32)))
    else:
        assert set(j['episodes']).isdisjoint(j['validation_episodes']) and len(j['episodes']) == j['budget']
        for key, digest in [('dataset', 'dataset_sha256'), ('validation_dataset', 'validation_sha256')]:
            assert sha(ROOT / j[key]) == j[digest]
            with np.load(ROOT / j[key]) as d:
                a = d['actions']
                splits.append(dict(a=a, cond=np.empty((len(a), 0), np.float32)))
    initial = None
    if j.get('initialization'):
        rep = load_rep(ROOT / j['initialization'])
        assert set(rep.meta['source_tasks']) == set(t for t in TASKS if t != j['target'])
        assert rep.act_dim * H == splits[0]['a'].shape[1] and rep.chunk == H and rep.cond_mode == 'none'
        initial = rep.vae
    directory = ROOT / out
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'args.json', dict(config=cfg, job=j,
               initialization_sha256=sha(ROOT / j['initialization']) if initial is not None else None))
    trace = []
    def record(row):
        trace.append(row)
        write_json(directory / 'learning.json', trace)
        print(json.dumps(row), flush=True)
    rep, extra = train_vae(*splits, 8, .001, 'none', 20000, 'cpu', seed=j['seed'], hidden=256,
                           layers=3, bs=256, lr=.001, chunk=H, initial_vae=initial, trace_callback=record)
    assert all(torch.isfinite(v).all() for v in rep.state_dict().values())
    torch.manual_seed(12345)
    if source:
        with torch.no_grad():
            a, mask = torch.as_tensor(splits[1]['a']), torch.as_tensor(splits[1]['mask'])
            c = torch.empty((len(a), 0))
            rec = rep.decode(rep.encode(a * mask, c), c)
            score = dict(recon_mse=float((((rec - a) ** 2) * mask).sum() / mask.sum()),
                         mse_denominator='observed action scalars', r2=None, prior_bestN=None)
    else:
        score = evaluate(rep, splits[1]['a'], splits[1]['cond'])
    save_rep(rep, directory / 'vae.pt', **extra, **score, source_tasks=j['source_tasks'],
             adapted_target=None if source else j['target'], budget=j.get('budget'), seed=j['seed'],
             train_episodes=j.get('episodes'), validation_episodes=j.get('validation_episodes'),
             interface='all_native_decoded')
    write_json(directory / 'metrics.json', dict(**extra, **score, initial=trace[0],
               final_training_update=trace[-1], selected_validation_mse=score['recon_mse'],
               checkpoint_sha256=sha(directory / 'vae.pt'),
               heldout_role='source_validation' if source else 'target_validation_used_for_selection'))


def ppo_command(cfg, job, out, smoke=False):
    # Exact existing H4 PPO schedule, removing only the direct-arm std option.
    args = shared_ppo_command(dict(cfg, direct_sigma=.2), job, out, smoke)
    if '--direct_init_logstd' in args:
        at = args.index('--direct_init_logstd')
        del args[at:at+2]
    return args


def ppo(ident, out, smoke=False):
    from latact.action_reps import VAERep, load_rep, save_rep
    from latact.validate_mjx import source_hashes
    cfg, manifest, j = job_for(PLAN, ident, None if smoke else out)
    if smoke:
        assert out.startswith(f'runs_gpu/{GROUP}/smoke/')
    validation = json.loads((ROOT / f'runs_gpu/{GROUP}/validation/{j["target"]}.json').read_text())
    assert validation['checks_passed'] and validation['source_hashes'] == source_hashes()
    if j.get('representation_sha256'):
        assert sha(ROOT / j['representation']) == j['representation_sha256']
    rep = load_rep(ROOT / j['representation'])
    native_dim = {'hammer': 26, 'door': 28}[j['target']]
    assert isinstance(rep, VAERep) and (rep.dim, rep.act_dim, rep.chunk, rep.cond_mode) == (8, native_dim, H, 'none')
    if j['budget']:
        assert rep.meta['checkpoint_selection'] == 'best_validation_elbo' and rep.meta['adapted_target'] == j['target']
    elif j['method'] == 'vae_scratch':
        assert rep.meta['random_initialization_only'] and rep.meta['supervised_updates'] == 0
    else:
        assert set(rep.meta['source_tasks']) == set(t for t in TASKS if t != j['target'])
    directory = ROOT / out
    directory.mkdir(parents=True, exist_ok=True)
    save_rep(rep, directory / 'representation.pt', target=j['target'], budget=j['budget'], seed=j['seed'],
             core_sha256=sha(ROOT / j['representation']), core_path=j['representation'])
    args = ppo_command(cfg, j, out, smoke)
    write_json(directory / 'launch.json', dict(job=j, command=args, core_sha256=sha(ROOT / j['representation'])))
    subprocess.run(args, cwd=ROOT, check=True)


def summarize():
    from latact.transfer_h4_native_results import summarize as collect
    collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'fit', 'ppo', 'summarize'])
    p.add_argument('--job')
    p.add_argument('--out')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.action == 'prepare': prepare()
    elif a.action == 'fit': fit(a.job, a.out)
    elif a.action == 'ppo': ppo(a.job, a.out, a.smoke)
    else: summarize()


if __name__ == '__main__': main()
