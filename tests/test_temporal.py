import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from latact.action_reps import FullChunkRep,load_rep,save_rep
from latact.train_reps import chunkify


class TemporalTests(unittest.TestCase):
    def test_direct_chunks_keep_all_native_actions_in_time_order(self):
        import jax
        import jax.numpy as jnp
        from latact.ppo_jax import jax_decoder,initial_logstd
        with tempfile.TemporaryDirectory() as td,jax.default_device(jax.devices('cpu')[0]):
            for native in [26,28]:
                for H in [4,8]:
                    p=Path(td)/f'{native}_{H}.pt';save_rep(FullChunkRep(native,H),p)
                    rep=load_rep(p,native);dim,cond,decode,chunk=jax_decoder(p,native)
                    self.assertEqual((dim,cond,chunk),(native*H,'none',H))
                    z=np.arange(2*native*H,dtype=np.float32).reshape(2,-1)
                    got=np.asarray(decode(jnp.asarray(z),jnp.empty((2,0))))
                    np.testing.assert_array_equal(got.reshape(2,H,native),z.reshape(2,H,native))
                    np.testing.assert_array_equal(rep.decode(torch.from_numpy(z)).numpy(),z)
                    np.testing.assert_allclose(np.exp(initial_logstd(p,native,-1)),np.full(native*H,np.exp(-1)),atol=1e-7)

    def test_demo_chunks_pad_without_crossing_episode_boundary(self):
        a=np.arange(6,dtype=np.float32)[:,None]
        d=dict(a=a,episode=np.array([0,0,0,1,1,1]),cond=np.arange(12).reshape(6,2))
        out=chunkify(d,4)
        np.testing.assert_array_equal(out['a'],[[0,1,2,2],[1,2,2,2],[2,2,2,2],[3,4,5,5],[4,5,5,5],[5,5,5,5]])
        np.testing.assert_array_equal(out['cond'],d['cond'])

    def test_prepared_matrix_matches_budget_and_sigma_controls(self):
        p=Path(__file__).resolve().parents[1]/'experiments/temporal_v1'
        if not p.exists():self.skipTest('Temporal plan not prepared')
        m=json.loads((p/'manifest.json').read_text());owners=json.loads((p/'ownership.json').read_text())['jobs']
        self.assertEqual(m['counts'],dict(source_vae=20,ppo=156))
        self.assertEqual(len({j['out'] for j in m['jobs']}),176)
        self.assertEqual(list(owners.values()).count('local'),24)
        for j in m['jobs']:
            if j['kind']=='ppo':
                self.assertEqual(j['physical_batch'],131072)
                self.assertEqual(j['decision_batch']*j['horizon'],131072)
                if j['mode']=='direct':self.assertIn(j['horizon'],[4,8]);self.assertEqual(j['family'],'full')
                if j['family']=='vae':self.assertEqual(j['sigma'],1.)

    def test_direct_chunk_ppo_executes_distinct_commands_in_order(self):
        import jax
        import jax.numpy as jnp
        from latact import ppo_jax
        class Env:
            horizon=200
            def __init__(self,task,n,*args,**kwargs):self.n=n
            def reset(self,key):return jnp.zeros(self.n,dtype=jnp.int32),(jnp.zeros((self.n,46)),jnp.empty((self.n,0)))
            def step(self,state,action):
                expected=.1*(state%4+1)
                reward=-jnp.square(action[:,0]-expected)
                done=state+1==200;o=jnp.zeros((self.n,46));c=jnp.empty((self.n,0))
                return jnp.where(done,0,state+1),(o,c),reward,done,jnp.ones(self.n),o
        def fixed_network(key,sizes,last_scale):
            result=[dict(w=jnp.zeros((a,b)),b=jnp.zeros(b)) for a,b in zip(sizes[:-1],sizes[1:])]
            if last_scale==.01:result[-1]['b']=jnp.repeat(jnp.arange(1,5,dtype=jnp.float32)*.1,26)
            return result
        with tempfile.TemporaryDirectory() as td,jax.default_device(jax.devices('cpu')[0]):
            root=Path(td);rep=root/'direct.pt';save_rep(FullChunkRep(26,4),rep)
            argv=['ppo_jax','--task','hammer','--rep',str(rep),'--num_envs','2','--unroll','2','--epochs','1','--minibatches','1',
                  '--eval_envs','2','--hidden','8','--total_steps','16','--eval_initial','--out',str(root/'run')]
            with patch.object(sys,'argv',argv),patch.object(ppo_jax,'AdroitMJX',Env),patch.object(ppo_jax,'init_mlp',fixed_network),contextlib.redirect_stdout(io.StringIO()):
                ppo_jax.main()
            initial=json.loads((root/'run/initial_eval.json').read_text())
            self.assertAlmostEqual(initial['eval_return'],0.,places=8)
            self.assertEqual(initial['eval_success'],1.)


if __name__=='__main__':unittest.main()
