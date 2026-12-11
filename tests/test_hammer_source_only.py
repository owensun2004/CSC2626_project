import json
from pathlib import Path
import unittest
import numpy as np
import torch
from latact.action_reps import CVAE
from latact.train_reps import train_vae
from latact.hammer_source_only import SOURCES


class HammerSourceOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_all_source_refit_matches_fixed_manual_training_without_validation(self):
        rng = np.random.RandomState(9)
        split = dict(a=rng.randn(11, 4).astype('float32'), cond=np.empty((11, 0), np.float32))
        torch.manual_seed(3)
        original = CVAE(4, 0, 2, 8, 1)
        a, c = torch.tensor(split['a']), torch.tensor(split['cond'])
        opt = torch.optim.AdamW(original.parameters(), lr=.001, weight_decay=.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
        for _ in range(7):
            idx = torch.randint(0, len(a), (5,))
            rec, mu, lv = original(a[idx], c[idx])
            loss = ((rec-a[idx])**2).sum(-1).mean() + .001*(.5*(mu**2+lv.exp()-1-lv)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
        rep, meta = train_vae(split, None, 2, .001, 'none', 7, 'cpu', seed=3, hidden=8,
                               layers=1, bs=5, checkpoint_selection='fixed_final', lr_schedule_steps=10)
        for key, value in original.state_dict().items(): self.assertTrue(torch.equal(value, rep.vae.state_dict()[key]))
        self.assertEqual(meta['checkpoint_selection'], 'fixed_final')
        self.assertEqual(meta['best_update'], 7)
        self.assertEqual(meta['training_updates'], 7)
        self.assertIsNone(meta['best_validation_elbo'])
        self.assertIsNone(meta['val_kl'])
        self.assertTrue(all(r['validation_mse'] is None and r['validation_elbo'] is None for r in meta['learning_curve']))
        with self.assertRaises(ValueError):
            train_vae(split, split, 2, .001, 'none', 2, 'cpu', checkpoint_selection='fixed_final')

    def test_plan_has_no_target_demo_dependency_and_all_25_source_episodes(self):
        root = Path(__file__).resolve().parents[1]
        m = json.loads((root/'experiments/hammer_source_only_h4_v1/manifest.json').read_text())
        self.assertEqual(m['counts'], dict(source_vae=3, ppo=9))
        self.assertFalse(m['target_demos_used'])
        self.assertEqual(set(m['original_demo_sha256']), set(SOURCES))
        for j in m['jobs']:
            self.assertEqual(j['source_tasks'], [j['source']])
            self.assertNotIn('hammer', j['source_tasks'])
            self.assertEqual(j['target_demo_budget'], 0)
            if j['kind'] == 'source_vae':
                self.assertEqual(len(j['refit_episodes']), 25)
                self.assertTrue(set(j['selection_train_episodes']).isdisjoint(j['selection_validation_episodes']))
                self.assertEqual(set(j['selection_train_episodes'])|set(j['selection_validation_episodes']),set(j['refit_episodes']))
                with np.load(root/j['dataset']) as d:
                    self.assertEqual(d['all_actions'].shape[1], 96)
                    self.assertEqual(len(d['all_actions']),len(d['selection_train'])+len(d['selection_val']))
                    self.assertEqual(len(np.unique(d['episode'])),25)
            else:
                self.assertEqual(j['target'], 'hammer')
                self.assertIsNone(j['actor_checkpoint'])
                self.assertEqual(j['dependencies'], ['src_'+j['source']])


if __name__ == '__main__': unittest.main()
