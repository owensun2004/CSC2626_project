"""Exercise both full-native decoders through actual GPU PPO before production."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from latact.transfer_h4_native import GROUP, TARGETS


def main(site):
    os.chdir(ROOT)
    mon = ROOT / 'runs_gpu' / GROUP / 'monitor'
    mon.mkdir(parents=True, exist_ok=True)
    marker = mon / (site.upper() + '_SMOKE_DONE')
    if marker.exists(): return
    for task in TARGETS:
        out = f'runs_gpu/{GROUP}/smoke/{site}_{task}'
        subprocess.run([sys.executable, '-m', 'latact.transfer_h4_native', 'ppo', '--job',
                        f'ppo_{task}_vae_scratch_n0_s0', '--out', out, '--smoke'], check=True)
        data = list(csv.DictReader((ROOT / out / 'train.csv').open()))
        assert int(data[-1]['step']) == 4096
        from latact.action_reps import VAERep, load_rep
        rep = load_rep(ROOT / out / 'representation.pt')
        assert isinstance(rep, VAERep) and rep.chunk == 4 and rep.dim == 8
        assert rep.act_dim == {'hammer': 26, 'door': 28}[task]
    marker.write_text(json.dumps(dict(site=site, tasks=TARGETS, checks='Initial eval and two PPO updates; latent8 only, native H4 decoders')) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--site', required=True, choices=['local', 'fir'])
    main(p.parse_args().site)
