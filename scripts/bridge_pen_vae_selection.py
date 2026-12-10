"""Mirror the Pen correction study and collect complete models after training."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
import signal
import shlex
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
GROUP='pen_vae_selection_v1'
REMOTE='/scratch/kutyash/CSC2626_project/'+GROUP
SOCKET='/tmp/codex-cluster-ssh/fir'
HOST='fir'


def now():return datetime.now(timezone.utc).isoformat()


def ssh(command):
    if HOST == 'killarney':
        command = 'bash -lc ' + shlex.quote(command)
    return subprocess.run(['ssh','-S',SOCKET,'-o','BatchMode=yes','-o','ConnectTimeout=20',HOST,command],
                          capture_output=True,text=True,timeout=90,check=True).stdout


def rsync(args):
    subprocess.run(['rsync','-a','--timeout=90','-e',f'ssh -S {SOCKET} -o BatchMode=yes',*args],cwd=ROOT,check=True,timeout=240)


def audit(jobs,mon):
    import pickle
    import numpy as np
    import torch
    sys.path.insert(0,str(ROOT))
    from latact.action_reps import load_rep
    from run_transfer_suite import validate_output
    files=[]
    def finite(value):
        if isinstance(value,dict):return all(finite(x) for x in value.values())
        if isinstance(value,(list,tuple)):return all(finite(x) for x in value)
        if isinstance(value,(np.ndarray,float,int)):return bool(np.isfinite(value).all())
        return True
    for job in jobs:
        validate_output(job)
        d=ROOT/job['out']
        if job['kind']!='ppo':
            rep=load_rep(d/'vae.pt')
            assert rep.meta['checkpoint_selection']=='best_validation_elbo'
            m=json.loads((d/'metrics.json').read_text())
            selectable=[r for r in m['learning_curve'] if r['validation_elbo'] is not None]
            best=min(selectable,key=lambda r:r['validation_elbo'])
            assert best['update']==rep.meta['best_update']==m['best_update']
            assert abs(best['validation_mse']-m['recon_mse'])<1e-6
        for path in sorted(d.glob('*')):
            if path.suffix=='.pt':
                model=load_rep(path);assert all(torch.isfinite(v).all() for v in model.state_dict().values()),path
            elif path.suffix=='.pkl':
                with path.open('rb') as f:assert finite(pickle.load(f)),path
            else:continue
            files.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
    summary=ROOT/'runs_gpu'/GROUP/'summary'
    (summary/'validation.json').write_text(json.dumps(dict(checks_passed=True,completed_jobs=len(jobs),files=files,time=now()),indent=2)+'\n')


def main(group=GROUP,module='latact.pen_vae_selection',record='logs/pen-vae-selection-launch.json',plot_script=None,
         host='fir',socket=None,remote_root=None):
    global GROUP,REMOTE,HOST,SOCKET
    GROUP=group;HOST=host;SOCKET=socket or '/tmp/codex-cluster-ssh/'+host
    REMOTE=remote_root or '/scratch/kutyash/CSC2626_project/'+group
    smoke_marker=host.upper()+'_SMOKE_DONE'
    retired_marker=host.upper()+'_POOL_RETIRED'
    record=ROOT/record
    os.chdir(ROOT)
    manifest=json.loads((ROOT/'experiments'/GROUP/'manifest.json').read_text());jobs=manifest['jobs']
    owners=json.loads((ROOT/'experiments'/GROUP/'ownership.json').read_text())['jobs']
    mon=ROOT/'runs_gpu'/GROUP/'monitor';mon.mkdir(parents=True,exist_ok=True)
    claim=mon/'BRIDGE_CLAIM'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),time=now()),f)
    sent=set();errors=0
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    try:
        while True:
            try:
                done=[j for j in jobs if j['kind']!='ppo' and (ROOT/j['out']/'DONE').exists() and j['id'] not in sent]
                if done:
                    artifacts=[];markers=[]
                    for j in done:
                        d=ROOT/j['out'];markers.append(str((d/'DONE').relative_to(ROOT)))
                        artifacts.extend(str(p.relative_to(ROOT)) for p in d.iterdir() if p.is_file() and p.name not in ['DONE','FAILED','CLAIM','log.txt'])
                    for label,paths in [('artifacts',artifacts),('done',markers)]:
                        listing=mon/('upload-'+label+'.txt');listing.write_text('\n'.join(paths)+'\n')
                        rsync(['--files-from='+str(listing),'./',f'{HOST}:{REMOTE}/'])
                    sent.update(j['id'] for j in done)
                rsync(['--include=*/','--include=*.json','--include=*.csv','--include=DONE','--include=CLAIM','--include=FAILED',
                       '--include='+smoke_marker,'--exclude=*',f'{HOST}:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                queue=ssh("squeue -u kutyash -h -o '%i %T %M %j %R'")
                counts={}
                for kind in manifest['counts']:
                    selected=[j for j in jobs if j['kind']==kind]
                    counts[kind]=dict(planned=len(selected),done=sum((ROOT/j['out']/'DONE').exists() for j in selected),
                        running=sum((ROOT/j['out']/'CLAIM').exists() and not (ROOT/j['out']/'DONE').exists() for j in selected),
                        failed=[j['id'] for j in selected if (ROOT/j['out']/'FAILED').exists() and not (ROOT/j['out']/'DONE').exists()])
                remote_jobs=[j for j in jobs if j['kind']=='ppo' and owners[j['id']]==HOST]
                if all((ROOT/j['out']/'DONE').exists() for j in remote_jobs) and not (mon/retired_marker).exists():
                    launch=json.loads(record.read_text())
                    pools=[launch.get('slurm',{}).get(k) for k in ['pool','mig_pool','full_pool']]
                    pools=[p for p in pools if p]
                    if pools:
                        ssh('scancel '+' '.join(pools))
                        (mon/retired_marker).write_text(now()+'\n')
                status=dict(time=now(),counts=counts,bridge_pid=os.getpid(),sent_models=len(sent),slurm=queue.splitlines(),errors=errors,cluster=HOST)
                smoke_id=json.loads(record.read_text()).get('slurm',{}).get('smoke')
                if smoke_id and not (mon/smoke_marker).exists():
                    state=ssh(f"sacct -j {smoke_id} -n -X --format=State,ExitCode").strip()
                    status['smoke_test']=dict(job_id=smoke_id,state=state)
                    if any(word in state for word in ['FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY']):
                        status['startup_failure']=HOST+' smoke test failed; dependent production cannot start'
                        (mon/'cluster-startup-failed.json').write_text(json.dumps(dict(time=now(),job_id=smoke_id,state=state)))
                tmp=mon/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(mon/'status.json')
                subprocess.run([sys.executable,'-m',module,'summarize'],cwd=ROOT,check=True,timeout=120,stdout=subprocess.DEVNULL)
                if plot_script:
                    subprocess.run([sys.executable,str(ROOT/plot_script)],cwd=ROOT,check=True,timeout=120,stdout=subprocess.DEVNULL)
                if all(c['done']==c['planned'] for c in counts.values()):
                    rsync(['--exclude=monitor/','--exclude=smoke/',f'{HOST}:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                    audit(jobs,mon)
                    (mon/'STOP_CHECKINS').write_text(now()+'\n')
                    r=json.loads(record.read_text())
                    r.update(status='complete',finished_utc=now());record.write_text(json.dumps(r,indent=2)+'\n')
                    return
                print(json.dumps(status),flush=True)
            except Exception as e:
                errors+=1;print(json.dumps(dict(time=now(),error=str(e),errors=errors)),flush=True)
                (mon/'bridge-error.json').write_text(json.dumps(dict(time=now(),error=str(e),errors=errors)))
            time.sleep(60)
    finally:claim.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',default=GROUP)
    p.add_argument('--module',default='latact.pen_vae_selection');p.add_argument('--record',default='logs/pen-vae-selection-launch.json')
    p.add_argument('--plot-script')
    p.add_argument('--host',choices=['fir','killarney'],default='fir')
    p.add_argument('--socket');p.add_argument('--remote-root')
    a=p.parse_args();main(a.group,a.module,a.record,a.plot_script,a.host,a.socket,a.remote_root)
