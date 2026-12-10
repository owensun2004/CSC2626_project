"""Generic result mirroring with source-duration/all-demo-refit provenance audit."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bridge_pen_vae_selection as bridge
from latact.hammer_source_only import GROUP


def audit(jobs, mon):
    import numpy as np
    import pickle
    import torch
    from latact.action_reps import load_rep
    from latact.transfer import sha, write_json
    from run_transfer_suite import validate_output
    files=[]
    def finite(x):
        if isinstance(x,dict): return all(finite(v) for v in x.values())
        if isinstance(x,(list,tuple)): return all(finite(v) for v in x)
        if isinstance(x,(np.ndarray,int,float)): return bool(np.isfinite(x).all())
        return True
    for j in jobs:
        validate_output(j)
        d=ROOT/j['out']
        if j['kind']=='source_vae':
            rep=load_rep(d/'vae.pt');selected=load_rep(d/'selection_vae.pt')
            m=json.loads((d/'metrics.json').read_text());s=json.loads((d/'selection_metrics.json').read_text())
            best=min((v for v in s['learning_curve'] if v['validation_elbo'] is not None),key=lambda v:v['validation_elbo'])
            assert best['update']==s['best_update']==selected.meta['best_update']==m['training_updates']==rep.meta['training_updates']
            assert m['checkpoint_selection']==rep.meta['checkpoint_selection']=='fixed_final'
            assert len(rep.meta['train_episodes'])==25 and rep.meta['refit_all_source_demos']
            assert rep.meta['source_tasks']==[j['source']] and rep.meta['adapted_target'] is None
            assert all(v['validation_elbo'] is None and v['validation_mse'] is None for v in m['learning_curve'])
        else:
            rep=load_rep(d/'representation.pt')
            core=load_rep(ROOT/j['representation'])
            assert rep.meta['core_sha256']==sha(ROOT/j['representation'])
            assert all(torch.equal(v,rep.shared.state_dict()[k]) for k,v in core.state_dict().items())
        for p in sorted(d.iterdir()):
            if p.suffix=='.pt': assert all(torch.isfinite(v).all() for v in load_rep(p).state_dict().values())
            elif p.suffix=='.pkl':
                with p.open('rb') as f: assert finite(pickle.load(f))
            else: continue
            files.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size))
    write_json(ROOT/f'runs_gpu/{GROUP}/summary/validation.json',dict(checks_passed=True,completed_jobs=len(jobs),files=files,time=bridge.now()))


if __name__=='__main__':
    bridge.audit=audit
    bridge.main(group=GROUP,module='latact.hammer_source_only',record='logs/hammer-source-only-launch.json')
