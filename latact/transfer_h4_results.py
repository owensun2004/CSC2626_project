"""Compare completed H1/H4 transfer policies at equal physical interaction budgets."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from latact.transfer import ROOT, TASKS, sha, write_json

FIRST, LAST = 131072, 49938432


def efficiency(steps, success):
    steps, success = np.asarray(steps), np.asarray(success)
    keep = steps >= FIRST
    area = np.trapezoid(success[keep], steps[keep]) / (LAST - FIRST)
    hits = np.flatnonzero(success >= .9)
    sustained = [i for i in hits if np.all(success[i:] >= .9)]
    return dict(auc=float(area), first90=float(steps[hits[0]]) if len(hits) else np.nan,
                sustained90=float(steps[sustained[0]]) if sustained else np.nan)


def summarize(plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / 'scripts'))
    from full_action_baselines import load_baseline, draw_baseline
    m = json.loads((ROOT / plan / 'manifest.json').read_text())
    h1 = json.loads((ROOT / m['paired_h1_plan'] / 'manifest.json').read_text())
    group = m['group']
    out = ROOT / 'runs_gpu' / group / 'summary'
    media = ROOT / 'media' / group
    out.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    rows, curves, fits, traces, hashes = [], [], [], [], {}

    def add(j, horizon, baseline=False):
        folder = ROOT / j['out']
        if not (folder / 'DONE').exists(): return
        d = pd.read_csv(folder / 'train.csv').sort_values('step')
        assert int(d.step.iloc[-1]) == LAST and d.step.is_unique
        assert np.isfinite(d.eval_success).all() and d.eval_success.between(0, 1).all()
        meta = dict(target=j['target'], method=j['method'], budget=j['budget'], seed=j['seed'], horizon=horizon)
        e = efficiency(d.step, d.eval_success)
        rows.append(dict(**meta, late_success=float(d.eval_success.tail(3).mean()),
                         final_success=float(d.eval_success.iloc[-1]), **e, run=j['out']))
        initial = folder / 'initial_eval.json'
        if initial.exists():
            curves.append(dict(**meta, step=0, success=json.loads(initial.read_text())['eval_success']))
        curves.extend(dict(**meta, step=int(r.step), success=float(r.eval_success)) for r in d.itertuples())
        hashes[str((folder / 'train.csv').relative_to(ROOT))] = sha(folder / 'train.csv')

    for j in m['jobs']:
        folder = ROOT / j['out']
        if j['kind'] == 'ppo': add(j, 4)
        elif (folder / 'DONE').exists():
            a = json.loads((folder / 'metrics.json').read_text())
            meta = dict(target=j['target'], method=j.get('method', 'source'), budget=j.get('budget', 0), seed=j['seed'])
            fits.append(dict(**meta, validation_mse=a['recon_mse'], best_update=a['best_update']))
            traces.extend(dict(**meta, **r) for r in a['learning_curve'])
    for j in m['reused_ppo']: add(j, 4)
    for j in [*[j for j in h1['jobs'] if j['kind'] == 'ppo'], *h1['reused_ppo']]: add(j, 1)
    pen = pd.read_csv(ROOT / 'media/pen_vae_selection_v1/pen_h1_sr_vs_demos_per_seed.csv')
    for r in pen.itertuples():
        add(dict(target='pen', method=r.method, budget=int(r.target_training_demos), seed=int(r.seed), out=r.run), 1)
    baselines = {}
    for task in TASKS:
        _, stats = load_baseline(task)
        baselines[task] = stats
        for seed in [0, 1, 2]:
            add(dict(target=task, method='full', budget=-1, seed=seed, out=stats['source'] + f'/s{seed}'), 1, True)
    raw, learning = pd.DataFrame(rows), pd.DataFrame(curves)
    keys = ['target', 'method', 'budget', 'horizon']
    assert not raw.duplicated(keys + ['seed']).any()
    summary = raw.groupby(keys).agg(mean=('late_success', 'mean'), sd=('late_success', 'std'),
                auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'), n=('seed', 'count')).reset_index()
    thresholds = []
    for labels, data in raw.groupby(keys):
        row = dict(zip(keys, labels))
        for metric in ['first90', 'sustained90']:
            row[metric + '_reached'] = int(data[metric].notna().sum())
            row[metric + '_mean'] = float(data[metric].mean()) if len(data) == 3 and data[metric].notna().all() else np.nan
        thresholds.append(row)
    summary = summary.merge(pd.DataFrame(thresholds), on=keys)
    for name, data in [('rl_per_seed', raw), ('rl_learning', learning), ('rl_summary', summary),
                       ('vae_per_seed', pd.DataFrame(fits)), ('vae_learning', pd.DataFrame(traces))]:
        data.to_csv(out / (name + '.csv'), index=False)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    methods = [('vae_scratch', '#2563eb', 'Random init.'), ('vae_pretrained', '#ea580c', 'Pretrained')]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), layout='constrained', sharey=True)
    for ax, task in zip(axes, ['pen', 'relocate', 'door', 'hammer']):
        data = summary[(summary.target == task) & (summary.horizon == 4) & (summary.n == 3)]
        for method, color, label in methods:
            d = data[data.method == method].sort_values('budget')
            if len(d): ax.errorbar(d.budget, d['mean'] * 100, yerr=d.sd * 100, fmt='o-', color=color,
                                  linewidth=2.4, markersize=6, capsize=3, label=label)
        draw_baseline(ax, baselines[task])
        ax.set(title=task.title() + ('' if len(data) == 12 else ' (running)'), ylim=(-3, 106),
               xlim=(-.7, 20.7), xticks=[0, 2, 4, 8, 16, 20], yticks=[0, 25, 50, 75, 100])
        ax.grid(axis='y', alpha=.18)
    axes[0].legend(frameon=False, loc='lower right', fontsize=10)
    fig.suptitle('VAE transfer (H=4)', fontsize=21)
    fig.supxlabel('Target training demos')
    fig.supylabel('Success rate (%)')
    for ext in ['png', 'pdf', 'svg']: fig.savefig(media / ('four_task_sr_vs_demos.' + ext), dpi=200, bbox_inches='tight')
    fig.savefig(out / 'sr_vs_demos.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    # Primary comparison: equal physical steps; never average a changing number of seeds.
    for budget in [0, 2, 4, 8, 16, 20]:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), layout='constrained', sharey=True)
        for ax, task in zip(axes, ['pen', 'relocate', 'door', 'hammer']):
            for horizon in [1, 4]:
                for method, color, label in methods:
                    complete = raw[(raw.target == task) & (raw.horizon == horizon) &
                                   (raw.method == method) & (raw.budget == budget)]
                    if len(complete) != 3: continue
                    d = learning[(learning.target == task) & (learning.horizon == horizon) &
                                 (learning.method == method) & (learning.budget == budget)]
                    c = d.groupby('step').agg(mean=('success', 'mean'), sd=('success', 'std'), n=('seed', 'count'))
                    c = c[c.n == 3]
                    x = c.index.to_numpy() / 1e6
                    ax.plot(x, c['mean'] * 100, color=color, linestyle='-' if horizon == 4 else '--',
                            linewidth=2, label=f'H={horizon} {label}')
                    ax.fill_between(x, np.maximum(0, (c['mean'] - c.sd) * 100),
                                    np.minimum(100, (c['mean'] + c.sd) * 100), color=color, alpha=.09)
            d = learning[(learning.target == task) & (learning.method == 'full')]
            c = d.groupby('step').success.mean()
            ax.plot(c.index / 1e6, c * 100, color='#374151', linestyle=':', label='Full-action PPO')
            ax.set(title=task.title(), xlim=(0, 50), ylim=(-2, 103), xticks=[0, 10, 20, 30, 40, 50])
            ax.grid(alpha=.18)
        axes[0].legend(frameon=False, fontsize=8, loc='lower right')
        fig.suptitle(f'{budget} target demos', fontsize=20)
        fig.supxlabel('Environment steps (millions)')
        fig.supylabel('Success rate (%)')
        for ext in ['png', 'pdf', 'svg']: fig.savefig(media / (f'ppo_efficiency_n{budget}.' + ext), dpi=180, bbox_inches='tight')
        plt.close(fig)
    write_json(media / 'manifest.json', dict(horizon=4, primary_outcome='PPO sample efficiency',
               metric='Last-three GPU eval SR; AUC and first/sustained 90% from raw recorded curves',
               auc_interval=[FIRST, LAST], seed_groups='Plot only complete three-seed groups',
               physical_steps_exclude='Offline VAE compute and source/target demonstration acquisition',
               comparisons='H1 vs H4 includes different decision horizons and direct arm sequence dimension',
               baseline_eval_cadence='Owen raw H1 5M vs transfer H1/H4 1M', baselines=baselines, source_hashes=hashes))
    print(json.dumps(dict(completed_h4=int((raw.horizon == 4).sum()), completed_new_ppo=sum(
          j['kind'] == 'ppo' and (ROOT / j['out'] / 'DONE').exists() for j in m['jobs']), reused_ppo=30)))
