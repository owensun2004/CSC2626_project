import json
from pathlib import Path
import pickle
import tempfile
import unittest
import importlib.util
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from latact.action_reps import CVAE,VAERep,HybridRep,load_rep,save_rep
from latact.policy_transfer import actor,export_actor,expand_actor,import_actor,normalize,load_actor
from latact.transfer_suite import subsets


class TransferSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_nested_paired_subsets_hold_out_entire_episodes(self):
        ep=np.repeat(np.arange(25),4)
        for seed in range(3):
            selected,held=subsets(ep,seed,[2,4,8,16,20])
            previous=set()
            for n,eps in selected.items():
                self.assertEqual(len(eps),n);self.assertTrue(previous.issubset(eps));self.assertTrue(set(eps).isdisjoint(held));previous=set(eps)
        self.assertNotEqual(subsets(ep,0,[2])[0],subsets(ep,1,[2])[0])

    def test_hybrid_portable_roundtrip_and_jax_matches(self):
        import jax
        import jax.numpy as jnp
        from latact.ppo_jax import jax_decoder,initial_logstd
        with tempfile.TemporaryDirectory() as td,jax.default_device(jax.devices('cpu')[0]):
            rep=HybridRep(VAERep(CVAE(24,0,8,hidden=8,layers=1),'none'),26,list(range(2,26)))
            path=Path(td)/'hybrid.pt';save_rep(rep,path)
            restored=load_rep(path,26)
            z=torch.randn(5,10);c=torch.empty(5,0)
            expected=rep.decode(z,c).detach().numpy()
            np.testing.assert_array_equal(expected[:,:2],z.numpy()[:,8:])
            np.testing.assert_allclose(restored.decode(z,c).detach().numpy(),expected)
            dim,cond,decode,chunk=jax_decoder(str(path),26)
            self.assertEqual((dim,cond,chunk),(10,'none',1))
            np.testing.assert_allclose(np.asarray(decode(jnp.asarray(z),jnp.asarray(c))),expected,atol=1e-5)
            scales=np.exp(initial_logstd(str(path),26,0,np.log(.2)))
            np.testing.assert_allclose(scales,np.r_[np.ones(8),[.2,.2]],atol=1e-7)
            a=torch.randn(5,26)
            np.testing.assert_array_equal(restored.encode(a,c).detach().numpy()[:,8:],a.numpy()[:,:2])
            with self.assertRaises(ValueError):load_rep(path,24)
            with self.assertRaises(ValueError):HybridRep(rep.shared,26,[2]*24)

    def test_bc_expansion_preserves_function_with_new_inputs(self):
        source=actor(24,24,hidden=[16,8]);target=actor(46,26,hidden=[16,8])
        x=torch.randn(7,24);target_x=torch.randn(7,46);target_x[:,2:26]=x
        pi=expand_actor(export_actor(source),46,26,list(range(2,26)),list(range(2,26)))
        import_actor(target,pi)
        with torch.no_grad():
            np.testing.assert_allclose(target(target_x).numpy()[:,2:],source(x).numpy(),atol=1e-7)
            np.testing.assert_array_equal(target(target_x).numpy()[:,:2],np.zeros((7,2)))
        rms=(np.zeros(46,np.float32),np.ones(46,np.float32),100.)
        ck=dict(format='supervised_actor_v1',params=dict(pi=pi),obs_rms=rms,
                args=dict(task='hammer',obs_mode='std',rep='full',hidden=[16,8],seed=1))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'actor.pkl';path.write_bytes(pickle.dumps(ck))
            self.assertEqual(len(load_actor(path,'hammer','std','full',[16,8],1)['params']['pi']),3)
            with self.assertRaises(ValueError):load_actor(path,'pen','std','full',[16,8],1)
            with self.assertRaises(ValueError):load_actor(path,'hammer','std','full',[16,8],0)

    def test_dependency_gate_and_concurrent_exclusive_claim(self):
        file=Path(__file__).resolve().parents[1]/'scripts/run_transfer_suite.py'
        spec=importlib.util.spec_from_file_location('suite_runner',file)
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            prior=dict(id='prior',out='prior',dependencies=[])
            job=dict(id='ppo',out='ppo',dependencies=['prior'])
            byid={'prior':prior,'ppo':job}
            self.assertFalse(runner.ready(job,byid,root))
            (root/'prior').mkdir();(root/'prior/DONE').write_text('complete')
            self.assertTrue(runner.ready(job,byid,root))
            with ThreadPoolExecutor(max_workers=8) as pool:
                claimed=list(pool.map(lambda _:runner.claim(job,root),range(20)))
            self.assertEqual(sum(claimed),1)
            (root/'ppo/CLAIM').unlink();(root/'ppo/DONE').write_text('complete')
            self.assertFalse(runner.claim(job,root))

    def test_prepared_matrix_and_no_target_leakage(self):
        root=Path(__file__).resolve().parents[1];plan=root/'experiments/transfer_suite_v1'
        if not plan.exists():self.skipTest('Suite has not been prepared')
        manifest=json.loads((plan/'manifest.json').read_text());jobs=manifest['jobs']
        self.assertEqual(manifest['total_training_jobs'],272)
        self.assertEqual(manifest['counts'],dict(source_vae=3,source_bc=2,adapt_bc=60,adapt_vae=60,ppo=147))
        self.assertEqual(len(set(j['out'] for j in jobs)),272)
        for job in jobs:
            if job['kind'].startswith('adapt'):
                self.assertTrue(set(job['episodes']).isdisjoint(job['held_out_episodes']))
                if job['initialization']:self.assertNotIn(job['target'],job['source_tasks'])
                with np.load(root/job['dataset']) as data:self.assertEqual(set(np.unique(data['episode'])),set(job['episodes']))
            if job['kind']=='source_bc':self.assertNotIn(job['target'],job['sources'])
        ids={j['id'] for j in jobs}
        self.assertTrue(all(set(j['dependencies']).issubset(ids) for j in jobs))


if __name__=='__main__':unittest.main()
