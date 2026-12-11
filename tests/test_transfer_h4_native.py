import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from latact.action_reps import CVAE, VAERep, save_rep
from latact.train_reps import train_vae
from latact.transfer_h4_native import align_actions, native_chunks, ppo_command


class NativeTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_masks_preserve_original_trajectory_and_ignore_missing_values(self):
        rng = np.random.RandomState(3)
        tr = dict(a=rng.randn(17, 4).astype('float32'), cond=np.empty((17, 0), np.float32))
        va = dict(a=rng.randn(9, 4).astype('float32'), cond=np.empty((9, 0), np.float32))
        def fit(t, v): return train_vae(t, v, 2, .001, 'none', 30, 'cpu', seed=7, hidden=8, layers=1, bs=7)
        first, a = fit(tr, va)
        full, b = fit(dict(tr, mask=np.ones_like(tr['a'])), dict(va, mask=np.ones_like(va['a'])))
        self.assertEqual(a['best_validation_elbo'], b['best_validation_elbo'])
        for key, val in first.state_dict().items(): self.assertTrue(torch.equal(val, full.state_dict()[key]))
        masked, changed = [], []
        for data in [tr, va]:
            mask = np.ones_like(data['a']); mask[:, 1] = 0
            masked.append(dict(data, mask=mask))
            other = data['a'].copy(); other[:, 1] = 900
            changed.append(dict(data, a=other, mask=mask))
        first, a = fit(*masked)
        second, b = fit(*changed)
        self.assertEqual(a['best_validation_elbo'], b['best_validation_elbo'])
        self.assertEqual(a['learning_curve'][-1]['validation_mse'], b['learning_curve'][-1]['validation_mse'])
        for key, val in first.state_dict().items(): self.assertTrue(torch.equal(val, second.state_dict()[key]))
        self.assertEqual(a['best_update'], min((r for r in a['learning_curve'] if r['validation_elbo'] is not None),
                                             key=lambda r: r['validation_elbo'])['update'])
        with self.assertRaises(ValueError): fit(dict(tr, mask=np.zeros_like(tr['a'])), dict(va, mask=np.ones_like(va['a'])))

    def test_physical_control_alignment_masks_and_clipping(self):
        gear = [[1., 0, 0, 0, 0, 0]]
        source = dict(names=['arm', 'finger'], ctrlrange=[[-.75, .75], [-1, 1]], gear=gear * 2)
        target = dict(names=['missing', 'finger', 'arm'], ctrlrange=[[0, 1], [-1, 1], [-.3, .3]], gear=gear * 3)
        a = np.array([[.2, .7], [.8, -.6]], np.float32)
        aligned, mask, clips = align_actions(a, source, target)
        np.testing.assert_allclose(aligned, [[0, .7, .5], [0, -.6, 1]], atol=1e-6)
        np.testing.assert_array_equal(mask, [[0, 1, 1], [0, 1, 1]])
        np.testing.assert_array_equal(clips, [0, 0, 1])
        chunks = native_chunks(aligned, np.array([1, 1]), rows=np.array([10, 11])).reshape(2, 4, 3)
        np.testing.assert_array_equal(chunks[0], aligned[[0, 1, 1, 1]])
        with self.assertRaises(ValueError): native_chunks(aligned, np.array([1, 1]), rows=np.array([10, 12]))

    def test_entire_native_chunk_decoded_from_eight_latents(self):
        import jax
        import jax.numpy as jnp
        from latact.ppo_jax import jax_decoder, initial_logstd
        with tempfile.TemporaryDirectory() as tmp, jax.default_device(jax.devices('cpu')[0]):
            for native in [26, 28]:
                rep = VAERep(CVAE(native * 4, 0, 8, 16, 1), 'none', 4)
                p = Path(tmp) / f'{native}.pt'; save_rep(rep, p)
                z, c = torch.randn(5, 8), torch.empty(5, 0)
                dim, cond, decode, chunk = jax_decoder(p, native)
                self.assertEqual((dim, cond, chunk), (8, 'none', 4))
                expected = rep.decode(z, c).detach().numpy()
                self.assertEqual(expected.shape, (5, 4 * native))
                np.testing.assert_allclose(np.asarray(decode(jnp.array(z), jnp.array(c))), expected, atol=1e-5)
                np.testing.assert_array_equal(initial_logstd(p, native, 0, None), np.zeros(8))

    def test_manifest_is_paired_and_ppo_settings_are_preserved(self):
        root = Path(__file__).resolve().parents[1]
        m = json.loads((root / 'experiments/transfer_h4_native_v1/manifest.json').read_text())
        old = json.loads((root / 'experiments/transfer_h4_all_v1/manifest.json').read_text())
        cfg = json.loads((root / 'experiments/transfer_h4_native_v1/config.json').read_text())
        byout = {j['out']: j for j in old['jobs']}
        self.assertEqual(m['counts'], dict(source_vae=2, adapt_vae=60, ppo=72))
        self.assertEqual(len({j['out'] for j in m['jobs']}), 134)
        for j in m['jobs']:
            if j['kind'] == 'ppo':
                ref = byout[j['paired_shared_run']]
                for k in ['target', 'method', 'budget', 'seed', 'physical_batch']: self.assertEqual(j[k], ref[k])
                args = ppo_command(cfg, j, j['out'])
                self.assertNotIn('--direct_init_logstd', args)
                self.assertNotIn('--bc_demos', args)
                self.assertEqual(args[args.index('--unroll') + 1], '8')
                self.assertEqual(args[args.index('--total_steps') + 1], '50000000')
            elif j['kind'] == 'source_vae': self.assertNotIn(j['target'], j['source_tasks'])
            else:
                ref = byout[j['paired_shared_rep']]
                self.assertEqual(j['episodes'], ref['episodes'])
                self.assertEqual(j['validation_episodes'], ref['validation_episodes'])
                self.assertTrue(set(j['episodes']).isdisjoint(j['validation_episodes']))
                with np.load(root / j['dataset']) as data:
                    self.assertEqual(data['actions'].shape[1], 4 * {'hammer': 26, 'door': 28}[j['target']])


if __name__ == '__main__': unittest.main()
