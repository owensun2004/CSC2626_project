import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from latact.action_reps import CVAE,VAERep,HybridRep,save_rep,load_rep
from latact.transfer_h1_all import ppo_command


class AllTaskH1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_all_arm_interfaces_torch_jax_roundtrip(self):
        import jax
        import jax.numpy as jnp
        from latact.ppo_jax import jax_decoder,initial_logstd
        with tempfile.TemporaryDirectory() as tmp,jax.default_device(jax.devices('cpu')[0]):
            for native,arms in [(30,6),(28,4),(26,2)]:
                rep=HybridRep(VAERep(CVAE(24,0,8,8,1),'none'),native,list(range(arms,native)))
                p=Path(tmp)/f'{native}.pt';save_rep(rep,p)
                restored=load_rep(p,native);z=torch.randn(3,8+arms);c=torch.empty(3,0)
                with torch.no_grad():expected=rep.decode(z,c).numpy()
                np.testing.assert_array_equal(expected[:,:arms],z.numpy()[:,8:])
                dim,cond,decode,chunk=jax_decoder(p,native)
                self.assertEqual((dim,cond,chunk),(8+arms,'none',1))
                np.testing.assert_allclose(np.asarray(decode(jnp.array(z),jnp.array(c))),expected,atol=1e-5)
                np.testing.assert_allclose(restored.decode(z,c).detach().numpy(),expected)
                np.testing.assert_allclose(np.exp(initial_logstd(p,native,0,np.log(.2))),np.r_[np.ones(8),np.full(arms,.2)],atol=1e-7)

    def test_budget_and_separate_arm_exploration(self):
        cfg=dict(total_steps=50000000,num_envs=4096,epochs=4,minibatches=32,policy_hidden='512,256,128',direct_sigma=.2,eval_every=1000000)
        for target in ['relocate','door','hammer']:
            args=ppo_command(cfg,dict(target=target,seed=0),'runs_gpu/test')
            get=lambda key:args[args.index(key)+1]
            self.assertEqual(get('--task'),target);self.assertEqual(get('--total_steps'),'50000000')
            self.assertEqual(get('--unroll'),'32');self.assertAlmostEqual(np.exp(float(get('--direct_init_logstd'))),.2)
            self.assertEqual(get('--init_logstd'),'0');self.assertNotIn('--bc_demos',args);self.assertNotIn('--actor_checkpoint',args)

    def test_matrix_zero_demo_controls_and_source_exclusion(self):
        root=Path(__file__).resolve().parents[1];plan=root/'experiments/transfer_h1_all_v1'
        m=json.loads((plan/'manifest.json').read_text());owners=json.loads((plan/'ownership.json').read_text())['jobs']
        self.assertEqual(m['counts'],dict(source_vae=2,adapt_vae=90,ppo=105))
        self.assertEqual(len({j['out'] for j in m['jobs']}),197)
        self.assertEqual(len(m['reused_ppo']),3);self.assertEqual(list(owners.values()).count('local'),15)
        for j in m['jobs']:
            if j['kind']=='adapt_vae':
                self.assertTrue(set(j['episodes']).isdisjoint(j['validation_episodes']))
                self.assertEqual(len(j['episodes']),j['budget'])
                if j['initialization']:self.assertNotIn(j['target'],j['source_tasks'])
            elif j['kind']=='source_vae':self.assertNotIn(j['target'],j['source_tasks'])
            elif j['budget']==0:
                self.assertNotIn('adaptation/',j['representation'])
                self.assertTrue(all(not dep.startswith(j['target']+'_vae_') for dep in j['dependencies']))
        for target in ['relocate','door','hammer']:
            results=[j for j in m['jobs'] if j['kind']=='ppo' and j['target']==target]+[j for j in m['reused_ppo'] if j['target']==target]
            self.assertEqual(len(results),36)
            self.assertEqual({j['budget'] for j in results},{0,2,4,8,16,20})


if __name__=='__main__':unittest.main()
