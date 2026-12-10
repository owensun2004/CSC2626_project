"""Smoke-gated native H4 ablation local launch; existing exclusive job claims apply."""
from pathlib import Path
import os
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
subprocess.run([sys.executable, 'scripts/run_transfer_h4_native_smoke.py', '--site', 'local'], check=True)
subprocess.run([sys.executable, 'scripts/run_pen_vae_selection_local.py', '--plan',
                'experiments/transfer_h4_native_v1'], check=True)
