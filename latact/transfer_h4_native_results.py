"""Matched all-native VAE versus shared-hand VAE/direct-arm learning curves."""
import json
import numpy as np
import pandas as pd
from latact.transfer import ROOT, write_json
from latact.transfer_h4_all import GROUP as OLD_GROUP
from latact.transfer_h4_native import GROUP, PLAN, TARGETS
from latact.transfer_h4_results import efficiency, LAST


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = json.loads((ROOT / PLAN / 'manifest.json').read_text())
    out, media = ROOT / 'runs_gpu' / GROUP / 'summary', ROOT / 'media' / GROUP
    out.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    rows, curves, fits = [], [], []
    for j in manifest['jobs']:
        d = ROOT / j['out']
        if j['kind'] != 'ppo':
            if (d / 'DONE').exists():
                m = json.loads((d / 'metrics.json').read_text())
                fits.append(dict(target=j['target'], method=j.get('method', 'source'), budget=j.get('budget', 0),
                                 seed=j['seed'], recon_mse=m['recon_mse'], best_update=m['best_update']))
            continue
        for interface, path in [('all_native_vae', j['out']), ('shared_vae_direct_arm', j['paired_shared_run'])]:
            folder = ROOT / path
            if not (folder / 'DONE').exists():
                continue
            data = pd.read_csv(folder / 'train.csv').sort_values('step')
            assert data.step.iloc[-1] == LAST and data.step.is_unique and np.isfinite(data.eval_success).all()
            meta = dict(target=j['target'], method=j['method'], budget=j['budget'], seed=j['seed'], interface=interface)
            rows.append(dict(**meta, late_success=data.eval_success.tail(3).mean(),
                             final_success=data.eval_success.iloc[-1], **efficiency(data.step, data.eval_success), run=path))
            initial = folder / 'initial_eval.json'
            if initial.exists():
                curves.append(dict(**meta, step=0, success=json.loads(initial.read_text())['eval_success']))
            curves.extend(dict(**meta, step=int(r.step), success=float(r.eval_success)) for r in data.itertuples())
    raw, learning = pd.DataFrame(rows), pd.DataFrame(curves)
    raw.to_csv(out / 'rl_per_seed.csv', index=False)
    learning.to_csv(out / 'rl_learning.csv', index=False)
    pd.DataFrame(fits).to_csv(out / 'vae_per_seed.csv', index=False)
    keys = ['target', 'method', 'budget', 'interface']
    assert not raw.duplicated(keys + ['seed']).any()
    summary = raw.groupby(keys).agg(mean=('late_success', 'mean'), sd=('late_success', 'std'),
                                   auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'), n=('seed', 'count')).reset_index()
    summary.to_csv(out / 'rl_summary.csv', index=False)
    completed = raw[raw.interface == 'all_native_vae']
    write_json(out / 'status.json', dict(ppo_done=len(completed), ppo_planned=72, vae_done=len(fits), vae_planned=62,
                                        comparison_plan=f'experiments/{OLD_GROUP}', complete=len(completed) == 72 and len(fits) == 62))
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    colors = {'all_native_vae': '#2563eb', 'shared_vae_direct_arm': '#ea580c'}
    labels = {'all_native_vae': 'All actions through VAE', 'shared_vae_direct_arm': 'Hand VAE + direct arm'}
    # Plot a new cohort only after all three seeds complete; archived controls are already complete.
    for budget in [0, 2, 4, 8, 16, 20]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout='constrained')
        any_new = False
        for row, method in enumerate(['vae_scratch', 'vae_pretrained']):
            for col, task in enumerate(TARGETS):
                ax = axes[row, col]
                for interface in colors:
                    d = learning[(learning.target == task) & (learning.method == method) &
                                 (learning.budget == budget) & (learning.interface == interface)]
                    if d.seed.nunique() != 3:
                        continue
                    any_new |= interface == 'all_native_vae'
                    agg = d.groupby('step').success.agg(['mean', 'std', 'count'])
                    agg = agg[agg['count'] == 3]
                    x, y, s = agg.index.to_numpy() / 1e6, agg['mean'].to_numpy() * 100, agg['std'].to_numpy() * 100
                    ax.plot(x, y, color=colors[interface], label=labels[interface])
                    ax.fill_between(x, np.maximum(y-s, 0), np.minimum(y+s, 100), color=colors[interface], alpha=.13)
                ax.set(title=f'{task.title()} · {"Scratch" if method == "vae_scratch" else "Pretrained"}', ylim=(0, 102), xlim=(0, 50))
                if col == 0: ax.set_ylabel('Success (%)')
                if row == 1: ax.set_xlabel('Environment steps (millions)')
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc='outside upper center', ncol=2)
        if any_new:
            for ext in ['png', 'pdf']:
                fig.savefig(media / f'learning_n{budget}.{ext}', dpi=180)
        plt.close(fig)


if __name__ == '__main__': summarize()
