"""L40S preflight: actual production batch, both tasks, two PPO updates each."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from latact.transfer_h4_native import GROUP,PLAN,ppo_command
from latact.transfer import sha


def main():
    from latact.action_reps import load_rep,save_rep
    os.chdir(ROOT)
    cfg=json.loads((ROOT/PLAN/'config.json').read_text())
    m=json.loads((ROOT/PLAN/'manifest.json').read_text())
    mon=ROOT/f'runs_gpu/{GROUP}/monitor';mon.mkdir(parents=True,exist_ok=True)
    marker=mon/'KILLARNEY_SMOKE_DONE'
    if marker.exists():return
    for task in ['hammer','door']:
        j=next(j for j in m['jobs'] if j['id']==f'ppo_{task}_vae_scratch_n0_s0')
        out=f'runs_gpu/{GROUP}/smoke/killarney_{task}'
        d=ROOT/out;d.mkdir(parents=True,exist_ok=True)
        rep=load_rep(ROOT/j['representation'])
        assert (rep.dim,rep.act_dim,rep.chunk,rep.cond_mode)==(8,{'hammer':26,'door':28}[task],4,'none')
        save_rep(rep,d/'representation.pt',core_sha256=sha(ROOT/j['representation']),smoke_only=True)
        args=ppo_command(cfg,j,out)
        # Two updates; preserve the production batch, network, optimizer and eval size.
        args[args.index('--total_steps')+1]=str(2*131072)
        subprocess.run(args,cwd=ROOT,check=True)
        rows=list(csv.DictReader((d/'train.csv').open()))
        assert int(rows[-1]['step'])==262144
        assert all(math.isfinite(float(r[k])) for r in rows for k in ['eval_success','eval_return','pg_loss','v_loss'])
    marker.write_text(json.dumps(dict(tasks=['hammer','door'],batch=131072,num_envs=4096,
             updates_per_task=2,checks='Production-size GPU PPO, initial and subsequent deterministic evaluations',
             device=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()))+'\n')


if __name__=='__main__':main()
