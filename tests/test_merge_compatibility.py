"""Regression checks for combining Week 3 representations with Door/Hammer BC."""
import contextlib
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from latact.action_reps import SAE, CVAE, VQ, VAERep, load_rep, save_rep
from latact import train_reps

try:
    import jax
    import jax.numpy as jnp
    from latact import ppo_jax
except ModuleNotFoundError:
    ppo_jax = None


ROOT = Path(__file__).resolve().parents[1]


def demo_data(path, action_dim=3):
    rng = np.random.RandomState(17)
    np.savez(path, actions=rng.uniform(-.8, .8, (24, action_dim)).astype(np.float32),
             episode=np.repeat(np.arange(6), 4), feat_none=np.empty((24, 0), np.float32),
             feat_hand=rng.randn(24, action_dim).astype(np.float32),
             feat_std=rng.randn(24, 39).astype(np.float32))


class TrainerMergeTests(unittest.TestCase):
    def test_vq_variants_preserve_seed_split_and_codebook(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo_data(root / "demos.npz")
            argv = ["train_reps", "--task", "door", "--demos", str(root / "demos.npz"), "--out", str(root / "out"),
                    "--dims", "2", "--conds", "hand", "--betas", "0.25", "--steps", "2", "--device", "cpu",
                    "--model", "vq", "--codebook", "4", "--hidden", "8", "--layers", "1",
                    "--seed", "7", "--split_seed", "13", "--val_episodes", "2", "--threads", "1"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                train_reps.main()
            paths = sorted((root / "out").glob("*.pt"))
            self.assertEqual(len(paths), 2)
            for path in paths:
                rep = load_rep(path)
                self.assertIsInstance(rep.vae, VQ)
                self.assertEqual(rep.vae.K, 4)
                self.assertEqual(rep.vae.snap, not path.stem.endswith("_cont"))
                self.assertEqual({k: rep.meta[k] for k in ("seed", "split_seed", "val_episodes")},
                                 dict(seed=7, split_seed=13, val_episodes=2))

    def test_seed_and_episode_split_work_with_vae_and_chunked_sae(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo_data(root / "demos.npz")
            for model, chunk in [("vae", 1), ("sae", 4)]:
                out = root / model
                argv = ["train_reps", "--task", "door", "--demos", str(root / "demos.npz"), "--out", str(out),
                        "--dims", "2", "--conds", "hand", "--betas", "0.001", "--steps", "2", "--device", "cpu",
                        "--model", model, "--chunk", str(chunk), "--hidden", "8", "--layers", "1",
                        "--seed", "7", "--split_seed", "13", "--val_episodes", "2", "--threads", "1"]
                with self.subTest(model=model), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    train_reps.main()
                    path, = out.glob("*.pt")
                    rep = load_rep(str(path))
                    self.assertEqual((rep.dim, rep.act_dim, rep.chunk), (2, 3, chunk))
                    self.assertEqual({k: rep.meta[k] for k in ("seed", "split_seed", "val_episodes")},
                                     dict(seed=7, split_seed=13, val_episodes=2))
                    self.assertTrue(all(torch.isfinite(v).all() for v in rep.state_dict().values()))
                    metrics, = out.glob("metrics_*.json")
                    self.assertEqual(json.loads(metrics.read_text())[0]["kind"], model)


@unittest.skipIf(ppo_jax is None, "GPU extra not installed (tests themselves use CPU)")
class JaxMergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device_context = jax.default_device(jax.devices("cpu")[0])
        cls.device_context.__enter__()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.device_context.__exit__(None, None, None)

    def assert_decoder_matches(self, path, action_dim, expected_chunk):
        rep = load_rep(str(path))
        dim, cond_mode, decode, chunk = ppo_jax.jax_decoder(str(path), action_dim)
        rng = np.random.RandomState(31)
        cond_dim = rep.vae.cond_dim if hasattr(rep, "vae") else 0
        z = rng.randn(5, dim).astype(np.float32)
        c = rng.randn(5, cond_dim).astype(np.float32)
        with torch.no_grad():
            expected = rep.decode(torch.as_tensor(z), torch.as_tensor(c)).numpy()
        actual = np.asarray(decode(jnp.asarray(z), jnp.asarray(c)))
        self.assertEqual(chunk, expected_chunk)
        self.assertEqual(cond_mode, rep.cond_mode)
        self.assertEqual(actual.shape, (5, action_dim * chunk))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_existing_door_hammer_decoders_remain_compatible(self):
        paths = sorted((ROOT / "reps").glob("*/extension_v1/*.pt"))
        if not paths:
            self.skipTest("Representation checkpoints not installed")
        for path in paths:
            task = path.parts[-3]
            with self.subTest(checkpoint=path.name, task=task):
                self.assert_decoder_matches(path, {"door": 28, "hammer": 26}[task], 1)

    def test_chunked_sae_jax_decoder_keeps_whitening(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sae.pt"
            sae = SAE(12, 2, 2, hidden=8, layers=1)
            sae.z_mean.copy_(torch.tensor([.4, 1.2]))
            sae.z_std.copy_(torch.tensor([.3, 2.1]))
            save_rep(VAERep(sae, "hand", chunk=4), path)
            self.assert_decoder_matches(path, 3, 4)

    def test_vq_snapped_and_continuous_jax_decoders(self):
        with tempfile.TemporaryDirectory() as td:
            vq = VQ(12, 2, 2, hidden=8, layers=1, K=4)
            vq.z_mean.copy_(torch.tensor([.4, -.2]))
            vq.z_std.copy_(torch.tensor([.3, 2.1]))
            for snap in [False, True]:
                vq.snap = snap
                path = Path(td) / f"vq_{snap}.pt"
                save_rep(VAERep(vq, "hand", chunk=4), path)
                self.assert_decoder_matches(path, 3, 4)

    def test_pen_goal_orientation_is_carried_into_physics(self):
        from latact.mjx_env import AdroitMJX
        env = AdroitMJX.__new__(AdroitMJX)
        env.task = "pen"
        env.target_quat = jnp.array([1., 0., 0., 0.])
        goal, anchor = env._sample(jax.random.split(jax.random.PRNGKey(9), 4))
        self.assertEqual(anchor.shape, (4, 4))
        np.testing.assert_array_equal(np.asarray(anchor), np.asarray(goal))
        np.testing.assert_array_equal(np.asarray(env._anchors(4, None)), np.tile([1., 0., 0., 0.], (4, 1)))

    def test_bc_only_resume_and_chunked_rollout_on_cpu(self):
        class FakeEnv:
            horizon = 200

            def __init__(self, task, num_envs, *args, **kwargs):
                self.n = num_envs

            def reset(self, key):
                return jnp.zeros(self.n, jnp.int32), (jnp.zeros((self.n, 39)), jnp.zeros((self.n, 0)))

            def step(self, state, action):
                step = state + 1
                done = step == self.horizon
                final = jnp.broadcast_to(step[:, None], (self.n, 39)).astype(jnp.float32) / self.horizon
                obs = jnp.where(done[:, None], 0., final)
                return (jnp.where(done, 0, step), (obs, jnp.zeros((self.n, 0))),
                        jnp.ones(self.n), done, jnp.ones(self.n), final)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo_data(root / "demos.npz", action_dim=28)

            def run(name, steps, extra):
                argv = ["ppo_jax", "--task", "door", "--num_envs", "2", "--unroll", "2",
                        "--eval_envs", "2", "--epochs", "1", "--minibatches", "1", "--hidden", "8",
                        "--total_steps", str(steps), "--bc_val_episodes", "2", "--demo_split_seed", "13",
                        "--out", str(root / name), *extra]
                with patch.object(sys, "argv", argv), patch.object(ppo_jax, "AdroitMJX", FakeEnv), \
                        contextlib.redirect_stdout(io.StringIO()):
                    ppo_jax.main()
                return root / name

            bc = run("bc", 1, ["--bc_demos", str(root / "demos.npz"), "--bc_steps", "1", "--bc_only"])
            self.assertTrue((bc / "bc.pkl").exists())
            self.assertFalse((bc / "train.csv").exists())
            resumed = run("resumed", 4, ["--bc_checkpoint", str(bc / "bc.pkl"), "--eval_initial"])
            self.assertTrue((resumed / "last.pkl").exists())
            chunk_path = root / "chunk.pt"
            save_rep(VAERep(CVAE(28*4, 0, 2, hidden=8, layers=1), "none", chunk=4), chunk_path)
            chunked = run("chunked", 16, ["--rep", str(chunk_path), "--eval_initial"])
            repeated = run("repeated", 16, ["--repeat", "4", "--eval_initial"])
            import csv
            for folder, expected_steps in [(resumed, 4), (chunked, 16), (repeated, 16)]:
                with (folder / "train.csv").open() as f:
                    row, = list(csv.DictReader(f))
                self.assertEqual(int(row["step"]), expected_steps)
                self.assertTrue(np.isfinite(float(row["v_loss"])))
                with (folder / "last.pkl").open("rb") as f:
                    ck = pickle.load(f)
                self.assertEqual(ck["args"]["reward_version"], "dapg_dense_v1")
                self.assertEqual(json.loads((folder / "initial_eval.json").read_text())["eval_return"], 200.)


if __name__ == "__main__":
    unittest.main()
