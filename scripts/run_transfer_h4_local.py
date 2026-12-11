"""Smoke-gated local H4 production supervisor, two workers, fixed ownership."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
MON = ROOT / 'runs_gpu/transfer_h4_all_v1/monitor'
MON.mkdir(parents=True, exist_ok=True)
try:
    subprocess.run([sys.executable, 'scripts/run_transfer_h4_smoke.py', '--site', 'local'], check=True)
    subprocess.run([sys.executable, 'scripts/run_pen_vae_selection_local.py', '--plan',
                    'experiments/transfer_h4_all_v1', '--after-local', 'transfer_h1_all_v1'], check=True)
except BaseException as error:
    (MON / 'local-launch-failed.json').write_text(json.dumps(dict(error=str(error), pid=os.getpid())) + '\n')
    raise
