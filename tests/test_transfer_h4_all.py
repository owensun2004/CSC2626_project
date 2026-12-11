import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from latact.action_reps import CVAE, VAERep, HybridRep, save_rep, load_rep
from latact.transfer_h4_all import ppo_command


class AllTaskH4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_hybrid_chunk_preserves_substep_and_native_actuator_order(self):
        import jax
        import jax.numpy as jnp
        from latact.ppo_jax import jax_decoder, initial_logstd
        with tempfile.TemporaryDirectory() as tmp, jax.default_device(jax.devices('cpu')[0]):
            for native, arms in [(30, 6), (28, 4), (26, 2)]:
                shared = VAERep(CVAE(96, 0, 8, 16, 1), 'none', 4)
                rep = HybridRep(shared, native, list(range(arms, native)))
                p = Path(tmp) / f'{native}.pt'
                save_rep(rep, p)
                restored = load_rep(p, native)
                z = torch.randn(3, 8 + 4 * arms)
                z[:, 8:] = torch.arange(4 * arms).float()
                c = torch.empty(3, 0)
                expected = rep.decode(z, c).detach().numpy().reshape(3, 4, native)
                np.testing.assert_array_equal(expected[:, :, :arms], z[:, 8:].numpy().reshape(3, 4, arms))
                np.testing.assert_allclose(expected[:, :, arms:], shared.decode(z[:, :8], c).detach().numpy().reshape(3, 4, 24))
                np.testing.assert_allclose(restored.decode(z, c).detach().numpy(), expected.reshape(3, -1))
                dim, cond, decode, chunk = jax_decoder(p, native)
                self.assertEqual((dim, cond, chunk), (8 + 4 * arms, 'none', 4))
                np.testing.assert_allclose(np.asarray(decode(jnp.array(z), jnp.array(c))), expected.reshape(3, -1), atol=1e-5)
                np.testing.assert_allclose(np.exp(initial_logstd(p, native, 0, np.log(.2))),
                                           np.r_[np.ones(8), np.full(4 * arms, .2)], atol=1e-7)
                encoded = restored.encode(torch.tensor(expected.reshape(3, -1)), c)
                np.testing.assert_array_equal(encoded.detach().numpy()[:, 8:], z.numpy()[:, 8:])
                self.assertEqual(shared.vae.cond_dim, 0)

    def test_ppo_preserves_physical_batch_and_separates_arm_noise(self):
        cfg = dict(total_steps=50000000, num_envs=4096, epochs=4, minibatches=32,
                   policy_hidden='512,256,128', direct_sigma=.2, eval_every=1000000)
        for task in ['pen', 'relocate', 'door', 'hammer']:
            args = ppo_command(cfg, dict(target=task, seed=1), 'runs_gpu/test')
            get = lambda flag: args[args.index(flag) + 1]
            self.assertEqual(get('--task'), task)
            self.assertEqual(int(get('--num_envs')) * int(get('--unroll')) * 4, 131072)
            self.assertEqual(get('--total_steps'), '50000000')
            self.assertEqual(get('--eval_every'), '1000000')
            self.assertEqual(get('--init_logstd'), '0')
            if task == 'pen': self.assertNotIn('--direct_init_logstd', args)
            else: self.assertAlmostEqual(np.exp(float(get('--direct_init_logstd'))), .2)
            for flag in ['--bc_demos', '--actor_checkpoint', '--repeat']:
                self.assertNotIn(flag, args)

    def test_matrix_pairs_h1_and_reuses_pen_without_duplicates(self):
        root = Path(__file__).resolve().parents[1]
        p = root / 'experiments/transfer_h4_all_v1/manifest.json'
        if not p.exists(): self.skipTest('Plan not prepared')
        m = json.loads(p.read_text())
        h1 = json.loads((root / 'experiments/transfer_h1_all_v1/manifest.json').read_text())
        old = {j['out']: j for j in h1['jobs']}
        self.assertEqual(m['counts'], dict(source_vae=3, adapt_vae=90, ppo=114))
        results = [j for j in m['jobs'] if j['kind'] == 'ppo'] + m['reused_ppo']
        self.assertEqual(len(results), 144)
        self.assertEqual(len({(j['target'], j['method'], j['budget'], j['seed']) for j in results}), 144)
        self.assertEqual(len({j['out'] for j in results}), 144)
        for j in m['jobs']:
            if j['kind'] == 'adapt_vae':
                for key in ['episodes', 'validation_episodes', 'dataset_sha256', 'validation_sha256']:
                    self.assertEqual(j[key], old[j['h1_reference']][key])
                self.assertTrue(set(j['episodes']).isdisjoint(j['validation_episodes']))
                if j['initialization']: self.assertNotIn(j['target'], j['source_tasks'])
            elif j['kind'] == 'source_vae': self.assertNotIn(j['target'], j['source_tasks'])
            elif j['budget'] == 0: self.assertNotIn('/adaptation/', j['representation'])
        for j in m['reused_ppo']: self.assertEqual((j['target'], j['horizon']), ('pen', 4))


if __name__ == '__main__': unittest.main()
