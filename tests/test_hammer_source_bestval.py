import json
from pathlib import Path
import unittest
import tempfile
import torch
from latact.hammer_source_bestval import PLAN,SOURCES,verify_selected
from latact.transfer_h4_all import ppo_command
from latact.transfer import sha


class BestValidationHammerTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.manifest=json.loads((cls.root/PLAN/'manifest.json').read_text())
        cls.config=json.loads((cls.root/PLAN/'config.json').read_text())
        torch.set_num_threads(1)

    def test_every_policy_uses_exact_saved_selection_checkpoint_not_refit(self):
        old=json.loads((self.root/'experiments/hammer_source_only_h4_v1/manifest.json').read_text())
        self.assertEqual(self.manifest['counts'],dict(ppo=9))
        self.assertEqual(self.manifest['new_vae_fits'],0)
        for source in SOURCES:
            prior=self.manifest['source_priors'][source]
            self.assertEqual(sha(self.root/prior['path']),sha(self.root/prior['original_checkpoint']))
            self.assertEqual(prior['checkpoint_selection'],'best_validation_elbo')
            self.assertFalse(prior['refit_after_selection'])
            previous=next(j for j in old['jobs'] if j['kind']=='source_vae' and j['source']==source)
            history=json.loads((self.root/prior['selection_metrics']).read_text())
            # Test the rejection without requiring distribution of superseded weights.
            archived=self.root/previous['out']/'vae.pt'
            if archived.exists():
                self.assertNotEqual(sha(self.root/prior['path']),sha(archived))
            with tempfile.TemporaryDirectory() as td:
                payload=torch.load(self.root/prior['path'],map_location='cpu',weights_only=True)
                payload['meta']['checkpoint_selection']='fixed_final'
                payload['meta']['refit_all_source_demos']=True
                invalid=Path(td)/'invalid_refit.pt';torch.save(payload,invalid)
                with self.assertRaises(AssertionError):
                    verify_selected(source,invalid,previous,history)
        for j in self.manifest['jobs']:
            prior=self.manifest['source_priors'][j['source']]
            self.assertEqual(j['representation_sha256'],prior['sha256'])
            self.assertEqual(j['source_best_update'],prior['best_update'])
            self.assertEqual(j['target_demo_budget'],0)
            self.assertIsNone(j['actor_checkpoint'])
            self.assertNotIn('hammer',j['source_tasks'])

    def test_correction_preserves_ppo_and_exploration_settings(self):
        old=json.loads((self.root/'experiments/hammer_source_only_h4_v1/config.json').read_text())
        job=dict(target='hammer',seed=0)
        self.assertEqual(ppo_command(old,job,'same/output'),ppo_command(self.config,job,'same/output'))
        self.assertEqual(self.config['checkpoint_selection'],'best_validation_elbo')
        self.assertEqual(self.config['source_train_demos'],20)
        self.assertEqual(self.config['source_validation_demos'],5)
        self.assertFalse(self.config['refit_after_selection'])


if __name__=='__main__':unittest.main()
