"""Audit the frozen random-decoder control with independent CPU rollouts.

No fitting: compare saved weights to fresh seeded initialization, check their
recorded hashes, and evaluate trained PPO versus constant/iid-latent controls.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def audit_seed(args):
    seed,n,reset_seed=args
    import numpy as np
    import pandas as pd
    import torch
    from latact.action_reps import CVAE,load_rep
    from latact.envs import make_env,SUCCESS_STEPS
    from latact.viz import load_policy,_acts
    torch.set_num_threads(1)
    rep_path=ROOT/f'reps/random_vae_pen_v1/s{seed}/vae.pt'
    torch.manual_seed(seed);fresh=CVAE(24,0,8,256,3)
    rep=load_rep(rep_path)
    exact=all(torch.equal(v,rep.vae.state_dict()[k]) for k,v in fresh.state_dict().items())
    assert exact,'Random model differs from its seeded initialization'
    manifest=json.loads((ROOT/'experiments/random_vae_pen_v1/manifest.json').read_text())
    saved=next(m for m in manifest['models'] if m['seed']==seed)['checkpoint_sha256']
    digest=hashlib.sha256(rep_path.read_bytes()).hexdigest();assert digest==saved
    folder=ROOT/f'runs_gpu/random_vae_pen_v1/ppo/pen/vae8random/std/s{seed}'
    with (folder/'last.pkl').open('rb') as f:checkpoint=pickle.load(f)
    assert set(checkpoint['params'])=={'pi','v','logstd'}
    assert checkpoint['params']['pi'][-1]['b'].shape==(8,)
    assert checkpoint['args']['rep']==str(rep_path.relative_to(ROOT))
    assert not any(checkpoint['args'].get(k) for k in ['bc_demos','bc_checkpoint','actor_checkpoint'])
    a,loaded,agent,rms=load_policy(str(folder/'last.pkl'))
    initial=json.loads((folder/'initial_eval.json').read_text())
    rows=[];z_values=[];action_values=[]
    for mode in ['trained_ppo','constant_z0','iid_gaussian_z']:
        goals=[];returns=[]
        with torch.no_grad():
            for ep in range(n):
                env=make_env('pen','std','none')
                o,_=env.reset(seed=reset_seed+ep)
                rng=np.random.RandomState(1000000+seed*10000+ep)
                total=goal=0.;done=False
                try:
                    while not done:
                        if mode=='trained_ppo':
                            z,actions=_acts(loaded,agent,rms,o)
                            z_values.append(z.numpy().copy());action_values.append(actions[0].copy())
                        else:
                            z=np.zeros((1,8),np.float32) if mode=='constant_z0' else rng.randn(1,8).astype(np.float32)
                            actions=[loaded.decode(torch.as_tensor(z),torch.empty((1,0))).clamp(-1,1)[0].numpy()]
                        o,r,te,tr,info=env.step(actions[0]);done=te or tr
                        goal+=info['success'];total+=r
                finally:env.close()
                goals.append(goal);returns.append(total)
        rows.append(dict(mode=mode,success=float(np.mean(np.array(goals)>SUCCESS_STEPS['pen'])),
            episode_return=float(np.mean(returns)),mean_goal_steps=float(np.mean(goals)),episodes=n))
    z=np.concatenate(z_values);acts=np.stack(action_values)
    with torch.no_grad():
        # A small input perturbation should produce a small output perturbation.
        probe=torch.as_tensor(np.random.RandomState(123).randn(100,8).astype(np.float32));c=torch.empty((100,0))
        change=loaded.decode(probe+.001,c)-loaded.decode(probe,c)
    jac=torch.autograd.functional.jacobian(lambda t:loaded.vae.decode(t[None],torch.empty((1,0)))[0],torch.ones(8))
    singular=torch.linalg.svdvals(jac).detach().numpy()
    df=pd.read_csv(folder/'train.csv')
    return dict(seed=seed,weights_exactly_match_initialization=exact,checkpoint_sha256_unchanged=True,
        optimizer_parameter_keys=list(checkpoint['params']),decoder_is_optimizer_parameter=False,
        initial_gpu_success=initial['eval_success'],final_gpu_success=float(df.eval_success.iloc[-1]),
        late_gpu_success=float(df.eval_success.tail(3).mean()),cpu_evaluations=rows,
        trained_latent_mean_norm=float(np.linalg.norm(z,axis=1).mean()),trained_latent_max_abs=float(np.abs(z).max()),
        trained_action_mean_std_across_time=float(acts.std(0).mean()),
        mean_abs_action_change_for_001_latent_perturbation=float(change.abs().mean()),
        decoder_jacobian_singular_values=singular.tolist(),decoder_jacobian_rank=int(np.sum(singular>1e-6)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--reset-seed',type=int,default=50000);a=p.parse_args()
    os.chdir(ROOT)
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(audit_seed,[(s,a.episodes,a.reset_seed) for s in [0,1,2]]))
    out=ROOT/'runs_gpu/random_vae_pen_v1/summary';out.mkdir(parents=True,exist_ok=True)
    report=dict(episodes_per_seed=a.episodes,reset_seed=a.reset_seed,checkpoint='last.pkl',seeds=rows,
        evaluation='Independent deterministic CPU MuJoCo rollouts for trained PPO; matched reset seeds for constant/iid latent controls',
        success='More than 20 successful physical steps per 200-step episode')
    (out/'random_decoder_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
