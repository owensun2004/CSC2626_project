"""Check actuator alignment and that target demonstrations cannot leak into source VAE fits."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import tempfile
import unittest

import numpy as np
import torch

from latact import transfer
from latact.action_reps import load_rep


class TransferTests(unittest.TestCase):
    def test_balanced_source_only_splits_and_target_controls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data").mkdir()
            mapping = transfer.actuator_mapping()
            for i, task in enumerate(transfer.TASKS):
                dim = mapping["tasks"][task]["native_dim"]
                actions = np.tile(np.linspace(-.4, .4, dim, dtype=np.float32), (50, 1))
                actions += i*.05
                np.savez(root / "data" / f"{task}_human.npz", actions=actions, episode=np.repeat(np.arange(25), 2))
            cfg = dict(transfer.DEFAULTS, train_examples=12, validation_examples=6, vae_steps=2, hidden=8, layers=1)
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = transfer.prepare(root=root, cfg=cfg)
                # Preparing twice must retain exactly the same settings and data hashes.
                self.assertEqual(manifest, transfer.prepare(root=root, cfg=cfg))
            self.assertEqual(manifest["ppo_runs"], 27)
            self.assertEqual(manifest["representation_models"], 8)
            self.assertEqual(mapping["tasks"]["pen"]["indices"], list(range(24)))
            for label in manifest["specs"]:
                spec = json.loads((root / transfer.DEFAULT_PLAN / "specs" / f"{label}.json").read_text())
                with np.load(root / spec["dataset"]) as data:
                    self.assertEqual(data["train_actions"].shape, (12, 24))
                    self.assertEqual(data["val_actions"].shape, (6, 24))
                    train_ids, val_ids = data["train_provenance"], data["val_provenance"]
                    if label != "target_pen":
                        self.assertNotIn(transfer.TASKS.index("pen"), train_ids[:, 0])
                        self.assertNotIn(transfer.TASKS.index("pen"), val_ids[:, 0])
                    counts = np.unique(train_ids[:, 0], return_counts=True)[1]
                    self.assertLessEqual(int(counts.max()-counts.min()), 1)
                    self.assertTrue(set(map(tuple, train_ids[:, [0, 2]])).isdisjoint(map(tuple, val_ids[:, [0, 2]])))
                    # Each selected action column must match its named target actuator.
                    for row, (task_index, source_row, _) in enumerate(train_ids):
                        task = transfer.TASKS[int(task_index)]
                        with np.load(root / "data" / f"{task}_human.npz") as original:
                            expected = original["actions"][int(source_row), mapping["tasks"][task]["indices"]]
                        np.testing.assert_array_equal(data["train_actions"][row], expected)
            queue = (root / transfer.DEFAULT_PLAN / "ppo.txt").read_text().splitlines()
            self.assertEqual(len(queue), 27)
            self.assertTrue(all("--bc_demos" not in shlex.split(c) and "--bc_checkpoint" not in shlex.split(c) for c in queue))
            label = "src_door_hammer"
            out = f"reps/{cfg['group']}/{label}"
            with contextlib.redirect_stdout(io.StringIO()):
                transfer.train(transfer.DEFAULT_PLAN, label, out, root=root)
            rep = load_rep(str(root / out / "vae_none_z8_b0.001.pt"))
            self.assertEqual(rep.meta["source_tasks"], ["door", "hammer"])
            self.assertNotIn("pen", rep.meta["source_tasks"])
            self.assertEqual((rep.dim, rep.act_dim, rep.cond_mode), (8, 24, "none"))
            self.assertTrue(all(torch.isfinite(v).all() for v in rep.state_dict().values()))

    def test_target_cannot_be_a_source(self):
        with self.assertRaises(AssertionError):
            transfer.conditions(dict(transfer.DEFAULTS, sources=["pen", "door", "hammer"]))


if __name__ == "__main__":
    unittest.main()
