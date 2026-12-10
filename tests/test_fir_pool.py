"""Exercise cross-process claims and shared BC preparation without a GPU."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PoolTests(unittest.TestCase):
    def test_bad_device_does_not_claim_any_experiment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "unused"
            command = shlex.join([sys.executable, "-c", "raise SystemExit(3)", "--out", str(out)])
            code = (
                "import sys;from pathlib import Path;"
                f"sys.path.insert(0,{str(ROOT / 'scripts')!r});import fir_pool;fir_pool.ROOT=Path({str(root)!r});"
                f"fir_pool.commands=lambda site,stage:([{command!r}] if stage=='ppo_all' else []);"
                "fir_pool.verify_device=lambda env:(_ for _ in ()).throw(RuntimeError('bad CUDA device'));"
                "sys.argv=['pool','--kind','test'];fir_pool.main()"
            )
            result = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, CUDA_VISIBLE_DEVICES="bad"),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn('device_unhealthy', result.stdout)
            self.assertFalse(out.exists())

    def test_worker_stops_after_first_command_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jobs = [shlex.join([sys.executable, "-c", "raise SystemExit(3)", "--out", str(root / f"job{i}")]) for i in range(3)]
            code = (
                "import sys;from pathlib import Path;"
                f"sys.path.insert(0,{str(ROOT / 'scripts')!r});import fir_pool;fir_pool.ROOT=Path({str(root)!r});"
                f"fir_pool.commands=lambda site,stage:({jobs!r} if stage=='ppo_all' else []);"
                "fir_pool.verify_device=lambda env:None;fir_pool.preflight=lambda lines:None;"
                "sys.argv=['pool','--kind','test'];fir_pool.main()"
            )
            result = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, CUDA_VISIBLE_DEVICES="test"),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertTrue((root / "job0/FAILED").exists())
            self.assertFalse((root / "job0/CLAIM").exists())
            self.assertFalse((root / "job1").exists())
            self.assertFalse((root / "job2").exists())

    def test_two_allocations_share_one_bc_without_duplicate_ppo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "fake_train.py"
            script.write_text(
                "import os,sys,time\nfrom pathlib import Path\n"
                "out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)\n"
                "with (out/'exclusive_call').open('x') as f:f.write(os.environ['CUDA_VISIBLE_DEVICES'])\n"
                "time.sleep(.1)\n"
                "if '--bc_only' in sys.argv:(out/'bc.pkl').write_text('test checkpoint')\n"
            )
            bc_out = root / "bc"
            bc = shlex.join([sys.executable, str(script), "--out", str(bc_out), "--bc_only"])
            jobs = [shlex.join([sys.executable, str(script), "--out", str(root / f"ppo{i}"),
                               "--bc_checkpoint", str(bc_out / "bc.pkl")]) for i in range(6)]
            bootstrap = (
                "import sys;from pathlib import Path;"
                f"sys.path.insert(0,{str(ROOT / 'scripts')!r});import fir_pool;"
                f"fir_pool.ROOT=Path({str(root)!r});"
                f"fir_pool.commands=lambda site,stage:({jobs!r} if stage=='ppo_all' else [{bc!r}]);"
                "fir_pool.preflight=lambda lines:None;"
                "fir_pool.verify_device=lambda env:None;"
                "sys.argv=['pool','--kind','test','--allocation-seconds','30','--start-reserve','1'];"
                "fir_pool.main()"
            )
            processes = [subprocess.Popen([sys.executable, "-c", bootstrap], env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                         for gpus in ("gpuA,gpuB", "gpuC,gpuD")]
            for process in processes:
                output, _ = process.communicate(timeout=30)
                self.assertEqual(process.returncode, 0, output)
            for out in [bc_out, *(root / f"ppo{i}" for i in range(6))]:
                self.assertTrue((out / "DONE").exists(), out)
                self.assertFalse((out / "CLAIM").exists(), out)
                self.assertIn((out / "exclusive_call").read_text(), {"gpuA", "gpuB", "gpuC", "gpuD"})


if __name__ == "__main__":
    unittest.main()
