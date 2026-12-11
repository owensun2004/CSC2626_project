"""Run with: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from latact.demos import load_demos
from latact.envs import make_env
from scripts.prepare_experiments import generate


ROOT = Path(__file__).resolve().parents[1]


class EnvironmentTests(unittest.TestCase):
    def test_corrected_rewards_against_native_sign_error(self):
        for task in ["door", "hammer"]:
            fixed, native = make_env(task), make_env(task)
            try:
                fixed.reset(seed=37)
                native.reset(seed=37)
                action = np.zeros(fixed.action_space.shape, np.float32)
                obs, corrected, *_ = fixed.step(action)
                raw_obs, buggy, *_ = native.env.step(action)
                u = native.unwrapped
                if task == "door":
                    distance = np.linalg.norm(u.data.site_xpos[u.grasp_site_id] - u.data.site_xpos[u.handle_site_id])
                else:
                    distance = np.linalg.norm(u.data.site_xpos[u.S_grasp_site_id] - u.data.xpos[u.obj_body_id])
                self.assertAlmostEqual(corrected, buggy - 0.2 * distance, places=10)
                np.testing.assert_allclose(obs["policy"], raw_obs, atol=1e-7)
            finally:
                fixed.close()
                native.close()

    def test_door_hand_condition_does_not_include_latch(self):
        env = make_env("door", cond_mode="hand")
        try:
            _, _ = env.reset(seed=0)
            u = env.unwrapped
            before = env._feats(u._get_obs().astype(np.float32))
            qp = u.data.qpos.copy()
            qp[-1] += 0.1
            u.set_state(qp, u.data.qvel.copy())
            after = env._feats(u._get_obs().astype(np.float32))
            np.testing.assert_array_equal(before["hand"], after["hand"])
            self.assertFalse(np.array_equal(before["std"], after["std"]))
        finally:
            env.close()

    def test_same_held_out_episodes_for_bc_and_representations(self):
        for task in ["door", "hammer"]:
            path = ROOT / "data" / f"{task}_human.npz"
            if not path.exists():
                self.skipTest("run scripts/prepare_data.py first")
            baseline = load_demos(path, "none", val_episodes=5, seed=0)
            held_out = set(baseline["val"]["episode"])
            self.assertEqual(len(held_out), 5)
            for cond in ["hand", "std", "priv"]:
                bc = load_demos(path, cond, "std", val_episodes=5, seed=0)
                self.assertEqual(held_out, set(bc["val"]["episode"]))
                self.assertTrue(held_out.isdisjoint(bc["train"]["episode"]))


class QueueTests(unittest.TestCase):
    def test_redirect_claim_blocks_an_already_loaded_queue(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first, transferred, queue = root / "first", root / "transferred", root / "jobs.txt"
            script = "import pathlib,sys,time; time.sleep(.7); pathlib.Path(sys.argv[-1], 'EXECUTED').write_text('yes')"
            lines = [shlex.join([sys.executable, "-c", script, "--out", str(out)]) for out in (first, transferred)]
            queue.write_text("\n".join(lines) + "\n")
            process = subprocess.Popen([sys.executable, "scripts/run_queue.py", str(queue), "--jobs", "1"],
                                       cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            deadline = time.monotonic() + 10
            while not (first / "CLAIM").exists():
                self.assertIsNone(process.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            transferred.mkdir()
            (transferred / "CLAIM").write_text(json.dumps(dict(owner_site="fir", redirected=True)))
            queue.write_text(lines[0] + "\n")
            output, _ = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, output)
            self.assertTrue((first / "DONE").exists())
            self.assertFalse((transferred / "EXECUTED").exists())
            self.assertFalse((transferred / "DONE").exists())
            self.assertTrue((transferred / "CLAIM").exists())

    def test_factorial_grid_and_sigma_checkpoint_reuse(self):
        queues = generate()
        self.assertEqual({k: len(v) for k, v in queues.items()}, dict(reps=2, bc=72, ppo=72, ppo_bc=72, sigma=32))
        outputs = []
        for stage, commands in queues.items():
            for command in commands:
                w = shlex.split(command)
                outputs.append(w[w.index("--out") + 1])
                if stage not in ["reps", "ppo"]:
                    self.assertEqual(w[w.index("--bc_val_episodes") + 1], "5")
                if "--bc_checkpoint" in w:
                    ck = w[w.index("--bc_checkpoint") + 1]
                    self.assertIn("/bc/", ck)
                    self.assertNotIn("/sigma/", ck)
        self.assertEqual(len(outputs), len(set(outputs)))

    def test_validation_rejects_moved_sites_with_stale_collision_geometry(self):
        try:
            from latact.validate_mjx import validation_checks
        except ModuleNotFoundError:
            self.skipTest("GPU extra not installed")
        report = dict(A_geometry_err=dict(max=0.2),
                      A_state_load_feature_err=dict(std=dict(max=1e-7)),
                      B_one_step=dict(std_obs_err=dict(median=1e-7, p99=1e-5),
                                      reward_err=dict(median=1e-6), success_agree=1.0),
                      C_open_loop_replay=dict(cpu_success=.24, gpu_success=.24))
        checks = validation_checks(report)
        self.assertFalse(checks["collision_geometry"])
        self.assertFalse(all(checks.values()))
        report["A_geometry_err"]["max"] = 1e-7
        self.assertTrue(all(validation_checks(report).values()))
        report["A_geometry_rotation_err"] = dict(max=.01)
        self.assertFalse(validation_checks(report)["collision_geometry"])

    def test_failed_job_releases_claim_and_can_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out, queue = root / "run", root / "jobs.txt"
            queue.write_text(shlex.join([sys.executable, "-c", "raise SystemExit(7)", "--out", str(out)]) + "\n")
            cmd = [sys.executable, "scripts/run_queue.py", str(queue), "--jobs", "1"]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertTrue((out / "FAILED").exists())
            self.assertFalse((out / "CLAIM").exists())
            queue.write_text(shlex.join([sys.executable, "-c", "print('ok')", "--out", str(out)]) + "\n")
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out / "DONE").exists())
            self.assertFalse((out / "FAILED").exists())
            self.assertFalse((out / "CLAIM").exists())


if __name__ == "__main__":
    unittest.main()
