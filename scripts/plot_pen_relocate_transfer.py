"""Presentation view of the completed H1 study, restricted to Pen and Relocate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from full_action_baselines import load_baseline, draw_baseline
from plot_transfer_panels import curves, style, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / 'media/transfer_h1_all_v1'
    source = json.loads((folder / 'four_task_final_manifest.json').read_text())
    assert source['status'] == 'final' and source['vae_policy_runs'] == 144
    raw = pd.read_csv(folder / 'four_task_per_seed.csv')
    data = raw[raw.target.isin(['pen', 'relocate'])].copy()
    assert len(data) == 72 and not data.duplicated(['target', 'method', 'budget', 'seed']).any()
    summary = data.groupby(['target', 'method', 'budget']).agg(
        mean=('success', 'mean'), sd=('success', 'std'), n=('seed', 'count')).reset_index()
    assert len(summary) == 24 and summary.n.eq(3).all()
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout='constrained', sharex=True, sharey=True)
    baselines = {}
    for ax, task in zip(axes, ['pen', 'relocate']):
        curves(ax, summary[summary.target == task])
        _, baseline = load_baseline(task)
        baselines[task] = baseline
        draw_baseline(ax, baseline)
        style(ax, task.title())
    axes[0].legend(loc='lower right', frameon=False, fontsize=11)
    fig.suptitle('VAE transfer (H=1)', fontsize=21)
    fig.supxlabel('Target training demos')
    fig.supylabel('Success rate (%)')
    save(fig, folder, 'pen_relocate_sr_vs_demos')
    data.to_csv(folder / 'pen_relocate_per_seed.csv', index=False)
    summary.to_csv(folder / 'pen_relocate_summary.csv', index=False)
    (folder / 'pen_relocate_manifest.json').write_text(json.dumps(dict(
        status='final', horizon=1, tasks=['pen', 'relocate'], vae_policy_runs=72,
        three_seed_points=24, source_manifest='four_task_final_manifest.json',
        metric=source['metric'], baselines=baselines,
        scope='Presentation view only; complete four-task results and running jobs preserved'), indent=2) + '\n')


if __name__ == '__main__': main()
