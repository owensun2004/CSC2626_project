import json
from pathlib import Path
import unittest

import numpy as np

from latact.pen_chunk_transfer import shared_chunks,ppo_command


class PenChunkTransferTests(unittest.TestCase):
    def test_canonical_actions_and_temporal_order_before_sampling(self):
        native=np.arange(7*30,dtype=np.float32).reshape(7,30)
        episodes=np.array([0,0,0,1,1,1,1]);indices=list(range(6,30))
        for h in [4,8]:
            result=shared_chunks(native,episodes,indices,h).reshape(7,h,24)
            for t in range(7):
                last=np.flatnonzero(episodes==episodes[t])[-1]
                for k in range(h):
                    np.testing.assert_array_equal(result[t,k],native[min(t+k,last),indices])
            sampled=result[[5,1,6]]
            np.testing.assert_array_equal(sampled[0,1],native[6,indices])
            np.testing.assert_array_equal(sampled[1,2],native[2,indices])

    def test_rejects_missing_frames_and_interleaved_episodes(self):
        a=np.zeros((5,24),np.float32)
        with self.assertRaises(ValueError):shared_chunks(a,np.array([0,0,1,1,1]),list(range(24)),4,rows=np.array([0,2,10,11,12]))
        with self.assertRaises(ValueError):shared_chunks(a,np.array([0,1,0,1,1]),list(range(24)),4)
        good=shared_chunks(a,np.array([0,0,1,1,1]),list(range(24)),8,rows=np.array([0,1,10,11,12]))
        self.assertEqual(good.shape,(5,192))

    def test_policy_budget_matches_h1_in_physical_steps(self):
        cfg=dict(physical_unroll=32,total_steps=50000000,num_envs=4096,epochs=4,minibatches=32,
                 policy_hidden='512,256,128',latent_sigma=1.,eval_every=1000000)
        for h in [4,8]:
            args=ppo_command(cfg,dict(horizon=h,seed=2),'runs_gpu/test')
            def get(flag):return args[args.index(flag)+1]
            self.assertEqual(int(get('--unroll')),32//h)
            self.assertEqual(int(get('--num_envs'))*int(get('--unroll'))*h,131072)
            self.assertEqual(get('--total_steps'),'50000000')
            self.assertEqual(float(get('--init_logstd')),0.)
            self.assertEqual(get('--eval_every'),'1000000')
            self.assertNotIn('--repeat',args);self.assertNotIn('--actor_checkpoint',args)

    def test_prepared_matrix_reuses_exact_h1_episodes(self):
        root=Path(__file__).resolve().parents[1];plan=root/'experiments/pen_chunk_transfer_v1'
        if not plan.exists():self.skipTest('Chunk study not prepared')
        m=json.loads((plan/'manifest.json').read_text());owners=json.loads((plan/'ownership.json').read_text())['jobs']
        h1=json.loads((root/'experiments/pen_vae_selection_v1/manifest.json').read_text())
        references={j['out']:j for j in h1['jobs']}
        self.assertEqual(m['counts'],dict(source_vae=2,adapt_vae=60,ppo=60))
        self.assertEqual(len({j['out'] for j in m['jobs']}),122)
        self.assertEqual(list(owners.values()).count('local'),20)
        for j in m['jobs']:
            if j['kind']=='adapt_vae':
                old=references[j['h1_reference']]
                for key in ['episodes','validation_episodes','dataset_sha256','validation_sha256']:
                    self.assertEqual(j[key],old[key])
                self.assertTrue(set(j['episodes']).isdisjoint(j['validation_episodes']))
                if j['initialization']:
                    self.assertNotIn('pen',j['source_tasks'])
                    self.assertEqual(j['dependencies'],[f'source_H{j["horizon"]}'])
            elif j['kind']=='ppo':
                self.assertEqual(j['decision_batch']*j['horizon'],131072)
            else:
                self.assertEqual(set(j['source_tasks']),{'relocate','door','hammer'})


if __name__=='__main__':unittest.main()
