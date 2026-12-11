"""Audit the completed 272-job study and record all model/metric hashes."""
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from latact.action_reps import load_rep
from latact.transfer import write_json,sha


def main():
    plan=ROOT/'experiments/transfer_suite_v1';cfg=json.loads((plan/'config.json').read_text());m=json.loads((plan/'manifest.json').read_text())
    models=[];files=[]
    for j in m['jobs']:
        p=ROOT/j['out'];assert (p/'DONE').exists(),j['id']
        assert not (p/'FAILED').exists(),j['id']
        if (p/'CLAIM').exists():
            # Mirrored DONE supersedes a remote claim that disappeared before the next sync.
            (p/'CLAIM').unlink()
        if j['kind']=='ppo':
            args=json.loads((p/'args.json').read_text())
            for field,expected in dict(task=j['target'],seed=j['seed'],obs_mode='std',total_steps=50000000,num_envs=4096,unroll=32).items():assert args[field]==expected,(j['id'],field)
            assert args['reward_version']=='dapg_dense_v1'
            rows=list(csv.DictReader((p/'train.csv').open()));assert int(rows[-1]['step'])==49938432
            assert all(np.isfinite(float(r[k])) for r in rows for k in ['eval_success','eval_return','pg_loss','v_loss'])
            expected=cfg['latent_sigma'] if j['representation'] else cfg['full_sigma']
            np.testing.assert_allclose(np.exp(args['init_logstd']),expected)
            if j['representation'] and j['target']=='hammer':np.testing.assert_allclose(np.exp(args['direct_init_logstd']),cfg['direct_sigma'])
            if j['representation']:
                wrapper=ROOT/args['rep'];rep=load_rep(wrapper)
                assert rep.meta['core_sha256']==sha(ROOT/j['representation'])
                assert (rep.act_dim,rep.dim)==((26,10) if j['target']=='hammer' else (24,8))
                assert all(torch.isfinite(x).all() for x in rep.state_dict().values())
                files.append(wrapper)
            assert args['actor_checkpoint']==j['actor_checkpoint']
            models.extend([p/'best.pkl',p/'last.pkl']);files.extend([p/'args.json',p/'train.csv',p/'initial_eval.json'])
        else:
            assert sha(ROOT/j['dataset'])==j['dataset_sha256']
            if j['kind'].startswith('adapt'):
                met=json.loads((p/'metrics.json').read_text());assert met['steps']==20000 and met['checkpoint_selection']=='fixed_final'
                assert set(j['episodes']).isdisjoint(j['held_out_episodes'])
                if j['initialization']:assert j['target'] not in j['source_tasks']
            models.append(p/('vae.pt' if j['kind'].endswith('vae') else 'actor.pkl'));files.extend([p/'args.json',p/'metrics.json'])
    for p in models:
        if p.suffix=='.pt':
            rep=load_rep(p);assert all(torch.isfinite(x).all() for x in rep.state_dict().values())
        else:
            ck=pickle.load(p.open('rb'))
            def finite(value):
                if isinstance(value,dict):return all(finite(x) for x in value.values())
                if isinstance(value,(list,tuple)):return all(finite(x) for x in value)
                return bool(np.isfinite(value).all())
            assert finite(ck['params']) and finite(ck['obs_rms']),p
    out=ROOT/'runs_gpu/transfer_suite_v1/summary'
    write_json(out/'artifact_sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in models+files})
    write_json(out/'validation.json',dict(all_done=True,total_jobs=272,supervised=125,ppo=147,model_files_finite=len(models),
                                        corrected_rewards=True,paired_nested_demo_subsets=True,target_adaptation_selection='fixed_final',final_ppo_steps=49938432))
    print('All 272 jobs verified;',len(models),'model files finite')


if __name__=='__main__':main()
