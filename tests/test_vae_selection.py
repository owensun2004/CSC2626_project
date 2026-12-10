import unittest

import numpy as np
import torch

from latact.action_reps import CVAE
from latact.train_reps import train_vae


class VAESelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matches_original_owen_training_weights(self):
        """Added diagnostics must not change sampling or checkpoint selection."""
        rng=np.random.RandomState(7)
        tr=dict(a=rng.randn(19,3).astype('float32'),cond=np.empty((19,0),np.float32))
        va=dict(a=rng.randn(11,3).astype('float32'),cond=np.empty((11,0),np.float32))
        steps=30;beta=.001
        torch.manual_seed(4)
        a,c=torch.tensor(tr['a']),torch.tensor(tr['cond'])
        av,cv=torch.tensor(va['a']),torch.tensor(va['cond'])
        original=CVAE(3,0,2,8,1);original.set_cond_stats(c)
        opt=torch.optim.AdamW(original.parameters(),lr=.001,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        best=float('inf');selected=None
        for it in range(steps):
            idx=torch.randint(0,len(a),(7,))
            rec,mu,lv=original(a[idx],c[idx])
            loss=((rec-a[idx])**2).sum(-1).mean()+beta*(.5*(mu**2+lv.exp()-1-lv)).sum(-1).mean()
            opt.zero_grad();loss.backward();opt.step();sched.step()
            if it%250==0 or it==steps-1:
                with torch.no_grad():
                    original.eval();rec,mu,lv=original(av,cv)
                    loss=((rec-av)**2).sum(-1).mean()+beta*(.5*(mu**2+lv.exp()-1-lv)).sum(-1).mean()
                    original.train()
                if loss.item()<best:
                    best=loss.item();selected={k:v.clone() for k,v in original.state_dict().items()}
        rep,extra=train_vae(tr,va,2,beta,'none',steps,'cpu',seed=4,hidden=8,layers=1,bs=7)
        self.assertEqual(extra['best_validation_elbo'],best)
        self.assertTrue(all(torch.equal(v,rep.vae.state_dict()[k]) for k,v in selected.items()))
        self.assertEqual([r['update'] for r in extra['learning_curve']],[0,1,30])

    def test_pretrained_fit_restores_selected_not_final_weights(self):
        initial=CVAE(3,0,2,8,1)
        tr=dict(a=np.ones((12,3),np.float32),cond=np.empty((12,0),np.float32))
        va=dict(a=-np.ones((8,3),np.float32),cond=np.empty((8,0),np.float32))
        snapshots={}
        def capture(row):
            snapshots[row['update']]={k:v.clone() for k,v in initial.state_dict().items()}
        rep,extra=train_vae(tr,va,2,.001,'none',260,'cpu',seed=3,hidden=8,layers=1,bs=8,lr=.02,
                            initial_vae=initial,trace_callback=capture)
        best=extra['best_update']
        self.assertNotEqual(best,260)
        self.assertTrue(all(torch.equal(v,rep.vae.state_dict()[k]) for k,v in snapshots[best].items()))
        self.assertTrue(any(not torch.equal(v,rep.vae.state_dict()[k]) for k,v in snapshots[260].items()))
        self.assertEqual(extra['checkpoint_selection'],'best_validation_elbo')

    def test_initialization_dimension_mismatch_is_rejected(self):
        data=dict(a=np.ones((3,3),np.float32),cond=np.empty((3,0),np.float32))
        with self.assertRaises(ValueError):
            train_vae(data,data,2,.001,'none',2,'cpu',initial_vae=CVAE(4,0,2,8,1))


if __name__=='__main__':unittest.main()
