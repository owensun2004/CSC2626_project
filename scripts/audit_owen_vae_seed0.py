"""Compare deployed N=20 seed-0 scratch VAEs with pinned public Owen checkpoints.

Download receipt: .tools/owen-vae-seed0-audit/download.json.
No model fitting or PPO is run. Checkpoints load with weights_only=True.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latact.action_reps import load_payload
from latact.demos import load_demos
from latact.train_reps import chunkify

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    downloaded = json.loads((ROOT / '.tools/owen-vae-seed0-audit/download.json').read_text())
    inputs = {(r['task'], r['horizon']): r for r in downloaded['files']}
    historic = pd.read_csv(ROOT / 'runs_gpu/transfer_h4_all_v1/summary/rl_per_seed.csv')
    current = pd.read_csv(ROOT / 'sites/adroit-transfer-results/dist/data/main-h4-per-seed.csv')
    report = dict(repo=downloaded['repo'], revision=downloaded['revision'],
                  torch_version=str(torch.__version__), fit_training_demos=20, validation_demos=5,
                  random_latent_samples=4096, latent_sampling_seed=0, rows=[])
    for horizon in [1, 4]:
        runs = historic[historic.horizon == 1] if horizon == 1 else current
        runs = runs[(runs.method == 'vae_scratch') & (runs.budget == 20) & (runs.seed == 0)]
        for run in runs.itertuples():
            reference = inputs[run.target, horizon]
            ours_path = ROOT / run.run / 'representation.pt'
            other_path = ROOT / reference['local_path']
            assert sha(other_path) == reference['sha256']
            ours = torch.load(ours_path, map_location='cpu', weights_only=True)
            if ours['kind'] == 'hybrid':
                ours = ours['shared']
            other = torch.load(other_path, map_location='cpu', weights_only=True)
            row = dict(task=run.target, horizon=horizon, ours=str(ours_path.relative_to(ROOT)),
                       owen=reference['remote_path'], ours_file_sha256=sha(ours_path),
                       owen_file_sha256=sha(other_path), ours_args=ours['args'], owen_args=other['args'])
            report['rows'].append(row)
            if ours['args'] != other['args']:
                row.update(status='different_action_interface', comparable=False,
                           explanation='Our shared-hand VAE excludes native arm controls; Owen decodes every native control.')
                continue
            assert ours['kind'] == other['kind'] == 'vae'
            assert ours['cond_mode'] == other['cond_mode'] == 'none'
            assert ours.get('chunk', 1) == other.get('chunk', 1) == horizon
            a, b = ours['state'], other['state']
            assert a.keys() == b.keys() and all(a[k].shape == b[k].shape for k in a)
            delta = torch.cat([(a[k].double()-b[k].double()).flatten() for k in a if a[k].numel()])
            decoder_delta = torch.cat([(a[k].double()-b[k].double()).flatten() for k in a if k.startswith('dec.')])
            row.update(comparable=True, status='identical' if all(torch.equal(a[k], b[k]) for k in a) else 'different_weights',
                       equal_tensors=sum(torch.equal(a[k], b[k]) for k in a), total_tensors=len(a),
                       weights_max_abs=float(delta.abs().max()), weights_rmse=float(delta.square().mean().sqrt()),
                       decoder_weights_max_abs=float(decoder_delta.abs().max()))
            first, second = load_payload(ours), load_payload(other)
            z = torch.from_numpy(np.random.RandomState(0).randn(4096, 8).astype('float32'))
            c = torch.empty((len(z), 0))
            with torch.no_grad():
                x, y = first.decode(z, c), second.decode(z, c)
                d = x.double()-y.double()
                row['prior_decode'] = dict(rmse=float(d.square().mean().sqrt()), max_abs=float(d.abs().max()),
                                           mean_abs=float(d.abs().mean()), samples=len(z), command_range=[-1, 1])
            split = load_demos(ROOT / f'data/{run.target}_human.npz', 'none')
            split = {k: chunkify(v, horizon) for k, v in split.items()}
            core = ours.get('meta', {}).get('core_path')
            fit_folder = (ROOT / core).parent if core else ROOT / 'reps/pen_chunk_transfer_v1/adaptation/pen/vae_scratch/H4/n20/s0'
            job = json.loads((fit_folder / 'args.json').read_text())['job']
            data_checks = {}
            for name, key in [('train', 'dataset'), ('val', 'validation_dataset')]:
                with np.load(ROOT / job[key]) as saved:
                    if 'actions' in saved:
                        actions = saved['actions']
                    else:
                        actions = saved['shared_actions']
                    if actions.shape[1] != split[name]['a'].shape[1]:
                        actions = chunkify(dict(a=actions, episode=saved['episode']), horizon)['a']
                    data_checks[name] = bool(np.array_equal(actions, split[name]['a']))
            row['same_default_owen_action_chunks'] = data_checks
            assert all(data_checks.values())
            actions = torch.from_numpy(split['val']['a'])
            c = torch.empty((len(actions), 0))
            with torch.no_grad():
                rx = first.decode(first.encode(actions, c), c)
                ry = second.decode(second.encode(actions, c), c)
                row['heldout'] = dict(chunks=len(actions), ours_mse=float(((rx-actions)**2).mean()),
                                      owen_mse=float(((ry-actions)**2).mean()),
                                      reconstruction_difference_rmse=float(((rx-ry)**2).mean().sqrt()))
            metrics = json.loads((fit_folder / 'metrics.json').read_text())
            row['ours_fit'] = {k:metrics.get(k) for k in ['checkpoint_selection', 'best_update', 'training_updates']}
    out = ROOT / 'logs/owen-vae-seed0-audit.json'
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for row in report['rows']:
        print(row['horizon'], row['task'], row['status'],
              row.get('prior_decode', {}), row.get('heldout', {}))
    print('Audit saved:', out)


if __name__ == '__main__':
    main()
