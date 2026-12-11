"""Check actual H4 hybrid GPU training before opening production workers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(site):
    os.chdir(ROOT)
    mon = ROOT / 'runs_gpu/transfer_h4_all_v1/monitor'
    mon.mkdir(parents=True, exist_ok=True)
    marker = mon / (site.upper() + '_SMOKE_DONE')
    if marker.exists():
        print('Smoke already passed:', marker, flush=True)
        return
    for task in ['hammer', 'door', 'relocate', 'pen']:
        out = f'runs_gpu/transfer_h4_all_v1/smoke/{site}_{task}'
        subprocess.run([sys.executable, '-m', 'latact.transfer_h4_all', 'ppo',
                        '--job', f'ppo_{task}_vae_scratch_n0_s0', '--out', out, '--smoke'], check=True)
        import csv
        rows = list(csv.DictReader((ROOT / out / 'train.csv').open()))
        assert int(rows[-1]['step']) == 4096
        from latact.action_reps import load_rep
        rep = load_rep(ROOT / out / 'representation.pt')
        assert rep.chunk == 4 and rep.dim == {'pen': 8, 'hammer': 16, 'door': 24, 'relocate': 32}[task]
    marker.write_text(json.dumps(dict(site=site, tasks=['hammer', 'door', 'relocate', 'pen'],
                                      checks='GPU initial eval and two PPO updates per task; temporal/native interfaces validated')) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--site', choices=['local', 'fir'], required=True)
    main(p.parse_args().site)
