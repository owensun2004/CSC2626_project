"""VAE-free directed coverage of H4 hand-action demonstration chunks.

python -m latact.motion_distance
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from latact.transfer import ROOT, sha, write_json

HORIZON = 4
SHARED_DIM = 24
TASKS = ('pen', 'relocate', 'door', 'hammer')


def align_actuators(reports):
    """Match Pen's shared hand/wrist names; verify identical physical scaling."""
    canonical = reports['pen']
    names = canonical['names']
    if len(names) != SHARED_DIM or len(set(names)) != SHARED_DIM:
        raise ValueError('Pen must define 24 unique canonical actuator names')
    result = {}
    for task, report in reports.items():
        if len(set(report['names'])) != len(report['names']):
            raise ValueError(f'Duplicate actuator names in {task}')
        indices = [report['names'].index(name) for name in names]
        bounds = np.asarray(report['ctrlrange'])[indices]
        if not np.array_equal(bounds, np.asarray(canonical['ctrlrange'])):
            raise ValueError(f'Shared control bounds differ for {task}; common normalization required')
        if not np.array_equal(np.asarray(report['gear'])[indices], np.asarray(canonical['gear'])):
            raise ValueError(f'Shared actuator gears differ for {task}')
        result[task] = dict(indices=indices, native_dim=len(report['names']))
    return dict(canonical_actuators=names, tasks=result,
                physical_ctrlrange=canonical['ctrlrange'], actuator_gear=canonical['gear'],
                normalized_bounds=[-1., 1.], normalization='Preserve VAE-input commands exactly; no task standardization')


def simulator_alignment():
    import mujoco
    from latact.envs import make_env
    reports = {}
    for task in TASKS:
        env = make_env(task)
        try:
            m = env.unwrapped.model
            reports[task] = dict(names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                                        for i in range(m.nu)],
                                 ctrlrange=m.actuator_ctrlrange.tolist(), gear=m.actuator_gear.tolist())
        finally:
            env.close()
    return align_actuators(reports)


def complete_chunks(actions, episodes, times, horizon=HORIZON):
    """Full consecutive windows only: no episode crossing or end padding.

    Return flattened chunks and their trajectory ID, original start row and time.
    Reject gapped or interleaved trajectories rather than treating gaps as motion.
    """
    actions, episodes, times = np.asarray(actions), np.asarray(episodes), np.asarray(times)
    if (actions.ndim != 2 or len(actions) == 0 or episodes.shape != (len(actions),)
            or times.shape != (len(actions),) or horizon < 1 or not np.isfinite(actions).all()):
        raise ValueError('Invalid action, trajectory, time or horizon arrays')
    windows, ids, starts, stamps = [], [], [], []
    for episode in np.unique(episodes):
        rows = np.flatnonzero(episodes == episode)
        if not np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)) or np.any(np.diff(times[rows]) != 1):
            raise ValueError(f'Trajectory {episode} is interleaved or has nonconsecutive frames')
        if len(rows) < horizon:
            raise ValueError(f'Trajectory {episode} has fewer than {horizon} frames')
        start = rows[:len(rows) - horizon + 1]
        index = start[:, None] + np.arange(horizon)[None]
        windows.append(actions[index].reshape(len(start), -1))
        ids.append(np.full(len(start), episode))
        starts.append(start)
        stamps.append(times[start])
    return tuple(np.concatenate(parts) for parts in (windows, ids, starts, stamps))


def trajectory_split(episodes, heldout=5, seed=0):
    unique = np.unique(episodes)
    if heldout < 1 or heldout >= len(unique):
        raise ValueError('Held-out count must leave at least one training trajectory')
    query = np.random.RandomState(seed).permutation(unique)[-heldout:]
    return np.setdiff1d(unique, query), query


def balanced_reference_samples(episodes, count, seeds):
    """Exact fixed-size, without-replacement sampling balanced across trajectories.

    A common quota is assigned to every source trajectory. Random trajectories
    receive any remainder. Reject insufficient per-trajectory capacity explicitly.
    """
    episodes = np.asarray(episodes)
    unique = np.unique(episodes)
    if len(unique) == 0 or count < len(unique):
        raise ValueError('Reference budget must cover every source trajectory')
    groups = [np.flatnonzero(episodes == ep) for ep in unique]
    quota, remainder = divmod(count, len(groups))
    needed = quota + bool(remainder)
    if any(len(group) < needed for group in groups):
        raise ValueError(f'Insufficient chunks for balanced budget {count}; reduce --reference-chunks')
    samples = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        extra = set(rng.permutation(len(groups))[:remainder].tolist())
        selected = np.concatenate([rng.choice(group, quota + (i in extra), replace=False)
                                   for i, group in enumerate(groups)])
        samples.append(np.sort(selected))
    return np.stack(samples)


def nearest_distances(queries, references, samples, query_block=256, reference_block=2048):
    """Exact squared Euclidean NN distances / dimension for each sampled set.

    Compute distances to the union of sampled references once, in bounded-memory
    float64 blocks, then minimize over each seed's actual reference membership.
    No model, whitening, approximate search or GPU is involved.
    """
    queries, references, samples = np.asarray(queries), np.asarray(references), np.asarray(samples)
    if (queries.ndim != 2 or references.ndim != 2 or queries.shape[1] != references.shape[1]
            or not len(queries) or not len(references) or samples.ndim != 2 or not samples.size
            or not np.issubdtype(samples.dtype, np.integer) or query_block < 1 or reference_block < 1
            or not np.isfinite(queries).all() or not np.isfinite(references).all()
            or samples.min() < 0 or samples.max() >= len(references)):
        raise ValueError('Invalid query/reference arrays, reference indices or block sizes')
    if any(len(np.unique(row)) != len(row) for row in samples):
        raise ValueError('Reference samples must not contain duplicate chunk indices')
    union = np.unique(samples)
    membership = np.zeros((len(samples), len(union)), dtype=bool)
    for seed, sample in enumerate(samples):
        membership[seed, np.searchsorted(union, sample)] = True
    result = np.full((len(samples), len(queries)), np.inf)
    for q in range(0, len(queries), query_block):
        query = queries[q:q + query_block]
        minimum = np.full((len(samples), len(query)), np.inf)
        for r in range(0, len(union), reference_block):
            indices = union[r:r + reference_block]
            distances = cdist(query, references[indices], metric='sqeuclidean')
            for seed, selected in enumerate(membership[:, r:r + reference_block]):
                if selected.any():
                    minimum[seed] = np.minimum(minimum[seed], distances[:, selected].min(axis=1))
        result[:, q:q + len(query)] = minimum / queries.shape[1]
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite nearest-neighbor distances')
    return result


def trajectory_means(distances, episodes):
    """Equal weighting across target trajectories, regardless of their length."""
    distances, episodes = np.asarray(distances), np.asarray(episodes)
    if distances.ndim != 2 or distances.shape[1] != len(episodes) or not len(episodes):
        raise ValueError('Distance/query-trajectory dimensions differ')
    ids = np.unique(episodes)
    per_trajectory = np.stack([distances[:, episodes == ep].mean(axis=1) for ep in ids], axis=1)
    return ids, per_trajectory, per_trajectory.mean(axis=1)


def plot_matrix(mean, sd, tasks, out, protocol='heldout'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 12})
    fig, ax = plt.subplots(figsize=(8.3, 6.3), layout='constrained')
    im = ax.imshow(mean, cmap='viridis_r', vmin=0, vmax=float(mean.max()))
    ax.set(xticks=range(len(tasks)), yticks=range(len(tasks)),
           xticklabels=[t.title() for t in tasks], yticklabels=[t.title() for t in tasks],
           xlabel='Target · all 25 demos' if protocol == 'all-demos' else 'Target · held-out trajectories',
           ylabel='Source · all 25 demos' if protocol == 'all-demos' else 'Source · training trajectories',
           title='Directed action coverage · H=4')
    for i in range(len(tasks)):
        for j in range(len(tasks)):
            rgba = im.cmap(im.norm(mean[i, j]))
            luminance = sum(w * c for w, c in zip([.2126, .7152, .0722], rgba[:3]))
            label = '0' if protocol == 'all-demos' and i == j else f'{mean[i, j]:.4f}\n±{sd[i, j]:.4f}'
            ax.text(j, i, label, ha='center', va='center',
                    color='white' if luminance < .48 else '#111827', fontsize=11)
    fig.colorbar(im, ax=ax, shrink=.86, label='Mean squared action distance · lower is better')
    if protocol == 'all-demos':
        fig.supxlabel('Diagonal fixed to zero', fontsize=11)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / f'directed_action_distance.{ext}', dpi=200)
    plt.close(fig)


def run(data_root, out, reference_chunks, seeds, heldout, split_seed, query_block, reference_block,
        *, protocol='all-demos'):
    import pandas as pd
    data_root, out = Path(data_root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if protocol not in ('all-demos', 'heldout'):
        raise ValueError('Unknown trajectory protocol')
    all_demos = protocol == 'all-demos'
    config = dict(tasks=list(TASKS), shared_dim=SHARED_DIM, horizon=HORIZON, chunk_dim=96,
                  protocol=protocol, diagonal='fixed_zero_by_convention' if all_demos else 'measured_disjoint_trajectories',
                  reference_chunks=reference_chunks, sampling_seeds=seeds,
                  heldout_trajectories=0 if all_demos else heldout,
                  split_seed=None if all_demos else split_seed, query_block=query_block, reference_block=reference_block,
                  metric='min_source(sum((target-source)**2)/96)',
                  aggregation='Mean within each target trajectory, then equal mean across target trajectories',
                  sampling='Without replacement; quotas differ by at most one across source trajectories',
                  paired_references='The same source/seed reference sample is reused for every target column',
                  windows='All consecutive length-4 windows; stride 1; drop incomplete end windows',
                  uncertainty='Sample standard deviation across source-reference subsampling seeds (ddof=1); trajectory pool fixed',
                  interpretation='Proposed predictor of transfer; not a validated measure of task similarity',
                  heldout_role='None; all trajectories used as source and query pools' if all_demos else
                  'Same fixed five held-out demo trajectories as prior VAE validation by default; not a new independent test set')
    # A new configuration needs a different destination; avoid mixing result protocols.
    write_json(out / 'config.json', config, immutable=True)
    alignment = simulator_alignment()
    write_json(out / 'actuator_mapping.json', alignment, immutable=True)
    pools, provenance, saved_samples, hashes = {}, {}, {}, {}
    for task in TASKS:
        path = data_root / f'{task}_human.npz'
        hashes[task] = sha(path)
        with np.load(path) as d:
            actions = d['actions'][:, alignment['tasks'][task]['indices']]
            if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1:
                raise ValueError(f'{task} commands are not normalized to [-1,1]; refusing task-wise scaling or clipping')
            chunks, episodes, rows, times = complete_chunks(actions, d['episode'], d['t'])
            assert chunks.shape[1] == 96
            if all_demos:
                train = held = np.unique(d['episode'])
            else:
                train, held = trajectory_split(d['episode'], heldout, split_seed)
        train_mask, query_mask = np.isin(episodes, train), np.isin(episodes, held)
        if not all_demos:
            assert not (train_mask & query_mask).any()
        train_episodes, query_episodes = episodes[train_mask], episodes[query_mask]
        sample = balanced_reference_samples(train_episodes, reference_chunks, seeds)
        pools[task] = dict(reference=chunks[train_mask], query=chunks[query_mask],
                           query_episodes=query_episodes, samples=sample)
        saved_samples[task + '_row'] = rows[train_mask][sample]
        saved_samples[task + '_episode'] = train_episodes[sample]
        saved_samples[task + '_t'] = times[train_mask][sample]
        for seed_index in range(len(seeds)):
            counts = np.unique(train_episodes[sample[seed_index]], return_counts=True)[1]
            assert len(counts) == len(train) and counts.max() - counts.min() <= 1
            assert len(sample[seed_index]) == reference_chunks
            if not all_demos:
                assert set(train_episodes[sample[seed_index]]).isdisjoint(held)
        provenance[task] = dict(data_path=str(path), data_sha256=hashes[task],
            reference_trajectories=train.tolist(), query_trajectories=held.tolist(),
            reference_query_disjoint=not all_demos,
            reference_pool_chunks=int(train_mask.sum()), query_chunks=int(query_mask.sum()),
            query_chunks_per_trajectory={str(ep): int((query_episodes == ep).sum()) for ep in held},
            reference_chunks_per_trajectory_per_seed=[{str(ep): int((train_episodes[s] == ep).sum()) for ep in train}
                                                     for s in sample])
    np.savez_compressed(out / 'reference_samples.npz', **saved_samples)
    write_json(out / 'splits.json', provenance)
    means, deviations = np.empty((4, 4)), np.empty((4, 4))
    seed_rows, trajectory_rows, cells = [], [], []
    for i, source in enumerate(TASKS):
        for j, target in enumerate(TASKS):
            source_pool, target_pool = pools[source], pools[target]
            fixed_zero = all_demos and source == target
            distance = (np.zeros((len(seeds), len(target_pool['query']))) if fixed_zero else
                        nearest_distances(target_pool['query'], source_pool['reference'], source_pool['samples'],
                                          query_block=query_block, reference_block=reference_block))
            ids, per_trajectory, overall = trajectory_means(distance, target_pool['query_episodes'])
            means[i, j] = overall.mean()
            deviations[i, j] = overall.std(ddof=1) if len(seeds) > 1 else 0.
            for k, seed in enumerate(seeds):
                seed_rows.append(dict(source=source, target=target, seed=seed, distance=float(overall[k]),
                                      diagonal_fixed_zero=fixed_zero))
                for e, ep in enumerate(ids):
                    trajectory_rows.append(dict(source=source, target=target, seed=seed, target_trajectory=int(ep),
                        target_chunks=int((target_pool['query_episodes'] == ep).sum()), distance=float(per_trajectory[k, e]),
                        diagonal_fixed_zero=fixed_zero))
            cell = dict(source=source, target=target, mean=float(means[i, j]), sd=float(deviations[i, j]),
                        seeds=len(seeds), source_reference_chunks=reference_chunks, target_trajectories=len(ids),
                        target_query_chunks=len(target_pool['query']), diagonal_fixed_zero=fixed_zero)
            cells.append(cell)
            print(json.dumps(cell), flush=True)
    assert np.isfinite(means).all() and (means >= 0).all() and (means <= 4 + 1e-12).all()
    for label, matrix in [('mean', means), ('std', deviations)]:
        pd.DataFrame(matrix, index=pd.Index(TASKS, name='source\\target'), columns=TASKS).to_csv(out / f'matrix_{label}.csv')
    pd.DataFrame(cells).to_csv(out / 'pair_summary.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(out / 'per_seed.csv', index=False)
    pd.DataFrame(trajectory_rows).to_csv(out / 'per_target_trajectory.csv', index=False)
    manifest = dict(config=config, matrix_mean=means.tolist(), matrix_std=deviations.tolist(), cells=cells,
                    data_sha256=hashes, reference_samples_sha256=sha(out / 'reference_samples.npz'),
                    code_sha256=sha(Path(__file__)), reference_query_trajectories_disjoint=not all_demos,
                    diagonal_computed=not all_demos,
                    source_budget_equal=True, source_trajectory_counts_balanced=True,
                    uses_vae=False, uses_policy_results=False, uses_gpu=False)
    write_json(out / 'results.json', manifest)
    plot_matrix(means, deviations, TASKS, out, protocol)
    header = '| Source → target | ' + ' | '.join(t.title() for t in TASKS) + ' |'
    table = [header, '|---|' + '---:|' * len(TASKS)]
    for i, task in enumerate(TASKS):
        table.append('| ' + task.title() + ' | ' + ' | '.join('0' if all_demos and i == j else f'{means[i,j]:.5f} ± {deviations[i,j]:.5f}'
                                                            for j in range(len(TASKS))) + ' |')
    text = '# Directed action coverage (H=4)\n\n' + '\n'.join(table) + '\n\n'
    pool_description = ('all 25 source and target trajectories; diagonal fixed to zero by convention' if all_demos else
                        f'{heldout} held-out target trajectories; measured diagonal uses disjoint trajectories')
    text += (f'Lower is better. Mean ± sample SD over {len(seeds)} source-reference subsamples, '
             f'{reference_chunks:,} reference chunks per source, {pool_description}. '
             'Rows are sources; columns are targets. Each trajectory has equal weight. '
             'Shared normalized actuator commands are preserved; no VAE or per-task standardization. '
             'Only complete, consecutive windows are used.\n\n'
             'This is a proposed predictor of transfer, not a validated task-similarity measure. '
             'The SD measures reference-subsampling variability, not uncertainty over trajectory selection.\n')
    (out / 'README.md').write_text(text)
    artifact_hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != 'artifact_hashes.json'}
    write_json(out / 'artifact_hashes.json', artifact_hashes)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data')
    p.add_argument('--out', type=Path)
    p.add_argument('--protocol', choices=['all-demos', 'heldout'], default='all-demos')
    p.add_argument('--reference-chunks', type=int, default=3000)
    p.add_argument('--sampling-seeds', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--heldout-trajectories', type=int, default=5)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--query-block', type=int, default=256)
    p.add_argument('--reference-block', type=int, default=2048)
    args = p.parse_args()
    seeds = [int(s) for s in args.sampling_seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        p.error('Sampling seeds must be distinct nonnegative 32-bit integers')
    out = args.out or ROOT / ('media/motion_distance_all_v2' if args.protocol == 'all-demos' else 'media/motion_distance_heldout_v2')
    run(args.data_root, out, args.reference_chunks, seeds, args.heldout_trajectories,
        args.split_seed, args.query_block, args.reference_block, protocol=args.protocol)


if __name__ == '__main__': main()
