"""Pen zero-demo control: random frozen VAE, with PPO as the only training.

prepare: construct three seed-matched initial VAEs and evaluate reconstruction.
run: wait for the existing local temporal batch and an idle GPU, then run PPO.
No source or target demonstrations train or normalize the VAE. Held-out actions
are used only to measure the unchanged random model's reconstruction/coverage.
"""
from datetime import datetime,timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
GROUP='random_vae_pen_v1'
PLAN=ROOT/'experiments'/GROUP
MON=ROOT/'runs_gpu'/GROUP/'monitor'


def now():return datetime.now(timezone.utc).isoformat()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def prepare():
    import numpy as np
    import torch
    from latact.action_reps import CVAE,VAERep,save_rep,load_rep
    from latact.train_reps import evaluate
    from latact.validate_mjx import source_hashes
    torch.set_num_threads(1)
    report=json.loads((ROOT/'runs_gpu/transfer_pen_v1/validation/pen.json').read_text())
    assert report['checks_passed'] and report['source_hashes']==source_hashes()
    data=ROOT/'data/transfer_suite_v1/pen_test.npz'
    prior_manifest=json.loads((ROOT/'experiments/transfer_suite_v1/manifest.json').read_text())
    reference=next(j for j in prior_manifest['jobs'] if j['id']=='pen_vae_scratch_n2_s0')
    assert hashlib.sha256(data.read_bytes()).hexdigest()==reference['test_sha256']
    with np.load(data) as d:actions=d['shared_actions'];episodes=d['episode']
    c=np.empty((len(actions),0),np.float32)
    cfg=dict(group=GROUP,task='pen',latent_dim=8,conditioning='none',hidden=256,layers=3,chunk=1,seeds=[0,1,2],
             supervised_updates=0,source_demonstrations=0,target_training_demonstrations=0,frozen_encoder_decoder=True,
             policy_observations='std',policy_bc=False,initial_sigma=1.,total_steps=50000000,num_envs=4096,unroll=32,
             epochs=4,minibatches=32,lr=.0003,policy_hidden='512,256,128',eval_every=1000000,eval_envs=256,
             target_test_episodes=np.unique(episodes).tolist(),target_test_sha256=reference['test_sha256'],
             encoder_used='Reconstruction metrics only; PPO uses the decoder',gpu_scheduling='after existing local temporal batch; two concurrent PPO workers')
    if (PLAN/'config.json').exists():assert json.loads((PLAN/'config.json').read_text())==cfg
    else:write(PLAN/'config.json',cfg)
    commands=[];metrics=[]
    for seed in cfg['seeds']:
        torch.manual_seed(seed);rep=VAERep(CVAE(24,0,8,256,3),'none').eval().requires_grad_(False)
        before={k:v.clone() for k,v in rep.state_dict().items()}
        folder=ROOT/'reps'/GROUP/f's{seed}';folder.mkdir(parents=True,exist_ok=True);p=folder/'vae.pt'
        if p.exists():
            existing=load_rep(p)
            assert all(torch.equal(v,existing.state_dict()[k]) for k,v in before.items())
        else:save_rep(rep,p,task='pen',seed=seed,source_tasks=[],supervised_updates=0,random_initialization_only=True,no_demo_normalization=True)
        torch.manual_seed(12345);m=evaluate(rep,actions,c,n_prior=256)
        assert all(torch.equal(v,rep.state_dict()[k]) for k,v in before.items())
        initial=json.loads((ROOT/f'reps/transfer_suite_v1/adaptation/pen/vae_scratch/n2/s{seed}/metrics.json').read_text())['initial']['heldout_mse']
        np.testing.assert_allclose(m['recon_mse'],initial,atol=1e-7)
        metrics.append(dict(seed=seed,**m,zero_action_mse=float(np.mean(actions**2)),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        write(folder/'metrics.json',metrics[-1]);write(folder/'args.json',dict(config=cfg,representation_seed=seed))
        (folder/'DONE').write_text('Random initialization only; no supervised fitting\n')
        out=f'runs_gpu/{GROUP}/ppo/pen/vae8random/std/s{seed}'
        commands.append(shlex.join(['python','-m','latact.ppo_jax','--task','pen','--obs_mode','std','--rep',str(p.relative_to(ROOT)),'--seed',str(seed),
            '--total_steps','50000000','--num_envs','4096','--unroll','32','--epochs','4','--minibatches','32','--lr','.0003',
            '--hidden','512,256,128','--init_logstd','0','--eval_every','1000000','--eval_envs','256','--eval_initial','--out',out]))
    (PLAN/'ppo.txt').write_text('\n'.join(commands)+'\n')
    write(PLAN/'manifest.json',dict(ppo_runs=3,supervised_fits=0,random_models=3,models=metrics,source='Torch CVAE default initialization matched to original scratch VAE seeds'))
    out=ROOT/'runs_gpu'/GROUP/'summary';out.mkdir(parents=True,exist_ok=True)
    import pandas as pd
    pd.DataFrame(metrics).to_csv(out/'random_reconstruction.csv',index=False)
    write(out/'random_reconstruction.json',dict(per_seed=metrics,mean_mse=float(np.mean([m['recon_mse'] for m in metrics])),
                                               sd_mse=float(np.std([m['recon_mse'] for m in metrics],ddof=1)),
                                               measured_on='five held-out Pen episodes; no model training or selection'))
    print(json.dumps(dict(models=3,ppo_runs=3,random_mean_reconstruction_mse=float(np.mean([m['recon_mse'] for m in metrics])))))


def temporal_active():
    record=ROOT/'logs/temporal-launch.json'
    if not record.exists():return False
    pid=json.loads(record.read_text()).get('local_ppo_pid')
    if not pid:return False
    path=Path('/proc')/str(pid)
    try:
        command=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        state=(path/'stat').read_text().split()[2]
        return state!='Z' and 'run_transfer_suite.py' in command and 'experiments/temporal_v1' in command
    except (FileNotFoundError,ProcessLookupError):return False


def gpu_idle():
    r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=20,check=True)
    if any(s.strip().isdigit() for s in r.stdout.splitlines()):return False
    r=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=20,check=True)
    return all(int(s.strip())<1024 for s in r.stdout.splitlines())


def run():
    MON.mkdir(parents=True,exist_ok=True);claim=MON/'CLAIM'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),started=now()),f)
    try:
        while temporal_active() or not gpu_idle():
            write(MON/'status.json',dict(phase='waiting_for_local_batch_and_idle_gpu',time=now(),pid=os.getpid(),planned_ppo=3))
            time.sleep(30)
        write(MON/'status.json',dict(phase='ppo',started=now(),pid=os.getpid(),planned_ppo=3))
        with (MON/'ppo.log').open('a') as log:
            subprocess.run([sys.executable,'scripts/run_queue.py',str((PLAN/'ppo.txt').relative_to(ROOT)),'--gpus','0','--per_gpu','2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        import pandas as pd
        rows=[]
        for seed in [0,1,2]:
            d=ROOT/f'runs_gpu/{GROUP}/ppo/pen/vae8random/std/s{seed}';assert (d/'DONE').exists()
            a=pd.read_csv(d/'train.csv');assert int(a.step.iloc[-1])==49938432
            assert __import__('numpy').isfinite(a[['eval_success','eval_return','pg_loss','v_loss']]).all().all()
            rows.append(dict(seed=seed,late_success=float(a.eval_success.tail(3).mean()),final_success=float(a.eval_success.iloc[-1]),steps=int(a.step.iloc[-1])))
        out=ROOT/'runs_gpu'/GROUP/'summary';pd.DataFrame(rows).to_csv(out/'rl_per_seed.csv',index=False)
        write(MON/'status.json',dict(phase='complete',finished=now(),completed_ppo=3,supervised_updates=0,rows=rows))
        (MON/'STOP_CHECKINS').write_text(now()+'\n')
        record=ROOT/'logs/random-vae-pen-launch.json';r=json.loads(record.read_text());r.update(status='complete',finished=now());write(record,r)
    finally:claim.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run']);a=p.parse_args()
    os.chdir(ROOT)
    if a.action=='prepare':prepare()
    else:run()
