"""Dependency-aware, bounded workers for the transfer suite (local or Fir).

Each PPO job has exactly one site owner. Cross-worker exclusive CLAIM files stop
duplicate execution on that site's shared filesystem. Completed prerequisites
must be present before a job may be claimed. Failed workers stop immediately.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from latact.transfer import write_json


def utc():return datetime.now(timezone.utc).isoformat()


def ready(job, byid, root=ROOT):
    return all((root/byid[d]['out']/'DONE').exists() for d in job['dependencies'])


def claim(job, root=ROOT):
    folder=root/job['out'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE').exists():return False
    try:
        with (folder/'CLAIM').open('x') as f:
            json.dump(dict(pid=os.getpid(),host=socket.gethostname(),job=job['id'],time=utc(),slurm_job_id=os.getenv('SLURM_JOB_ID')),f)
    except FileExistsError:return False
    if (folder/'DONE').exists():
        (folder/'CLAIM').unlink();return False
    return True


def validate_output(job, root=ROOT):
    folder=root/job['out']
    if job['kind']=='ppo':
        import csv,math
        rows=list(csv.DictReader((folder/'train.csv').open()))
        assert rows and int(rows[-1]['step'])==49938432,job['id']
        assert all(math.isfinite(float(r[k])) for r in rows for k in ['eval_success','eval_return','pg_loss','v_loss']),job['id']
        assert (folder/'last.pkl').exists() and (folder/'best.pkl').exists()
    else:
        path=folder/('vae.pt' if job['kind'] in ('source_vae','adapt_vae') else 'actor.pkl')
        assert path.exists(),path
        assert (folder/'metrics.json').exists()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('experiments/transfer_suite_v1'))
    p.add_argument('--mode',choices=['supervised','ppo'],required=True)
    p.add_argument('--site',choices=['local','fir','killarney'],default='local')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--allocation-seconds',type=int,default=0)
    p.add_argument('--reserve-seconds',type=int,default=5400)
    a=p.parse_args();os.chdir(ROOT)
    manifest=json.loads((a.plan/'manifest.json').read_text());byid={j['id']:j for j in manifest['jobs']}
    owners=json.loads((a.plan/'ownership.json').read_text())
    jobs=[j for j in manifest['jobs'] if (j['kind']=='ppo')==(a.mode=='ppo') and (a.mode!='ppo' or owners['jobs'][j['id']]==a.site)]
    assert a.workers>0
    stop=threading.Event();mutex=threading.Lock();children={};failed=[];started=time.monotonic()
    monitor=ROOT/'runs_gpu'/manifest.get('group','transfer_suite_v1')/'monitor';monitor.mkdir(parents=True,exist_ok=True)
    statuspath=monitor/f'{a.mode}-{a.site}-{socket.gethostname()}-{os.getpid()}.json'
    def status():
        counts=dict(planned=len(jobs),done=0,running=0,failed=0,pending=0)
        for j in jobs:
            d=ROOT/j['out'];state='done' if (d/'DONE').exists() else 'running' if (d/'CLAIM').exists() else 'failed' if (d/'FAILED').exists() else 'pending'
            counts[state]+=1
        with mutex:
            tmp=statuspath.with_suffix('.tmp');tmp.write_text(json.dumps(dict(time=utc(),pid=os.getpid(),mode=a.mode,site=a.site,counts=counts,
                                                children=list(children),failures=failed),indent=2));tmp.replace(statuspath)
    def interrupt(signum,frame):
        stop.set()
        with mutex:
            for child in children.values():
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    def worker(slot):
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 PYTHONUNBUFFERED='1',MUJOCO_GL='egl')
        if a.mode=='ppo':
            devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
            env['CUDA_VISIBLE_DEVICES']=devices[slot % len(devices)]
            env['JAX_PLATFORMS']='cuda'
            # Each Fir allocation requests one GPU; local workers share the checked GPU.
            subprocess.run([sys.executable,'-c',"import jax,jax.numpy as j; assert jax.default_backend()=='gpu'; assert float((j.ones(1)+1).block_until_ready()[0])==2"],
                           env=env,check=True,stdout=subprocess.DEVNULL)
        while not stop.is_set():
            if a.allocation_seconds and time.monotonic()-started>=a.allocation_seconds-a.reserve_seconds:break
            chosen=None
            for job in jobs:
                if not ready(job,byid):continue
                d=ROOT/job['out']
                if (d/'FAILED').exists():continue
                if claim(job):chosen=job;break
            if chosen is None:
                status()
                if all((ROOT/j['out']/'DONE').exists() for j in jobs):break
                if any((ROOT/j['out']/'FAILED').exists() for j in jobs):
                    raise RuntimeError('A selected job failed; investigate before retrying')
                stop.wait(10);continue
            job=chosen;d=ROOT/job['out']
            try:
                command=[sys.executable,*shlex.split(job['command'])[1:]]
                write_json(d/'runner.json',dict(time=utc(),host=socket.gethostname(),pid=os.getpid(),slot=slot,site=a.site,
                                               command=command,slurm_job_id=os.getenv('SLURM_JOB_ID')))
                if (d/'log.txt').exists():(d/'log.txt').rename(d/('log.previous-'+str(int(time.time()))+'.txt'))
                print(json.dumps(dict(event='start',job=job['id'],time=utc(),slot=slot)),flush=True)
                with (d/'log.txt').open('w') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    with mutex:children[child.pid]=child
                    if stop.is_set():os.killpg(child.pid,signal.SIGTERM)
                    status();code=child.wait()
                    with mutex:children.pop(child.pid,None)
                if code:raise RuntimeError(f'exit_code={code}; inspect {d}/log.txt')
                validate_output(job)
                (d/'DONE').write_text(utc()+'\n');(d/'FAILED').unlink(missing_ok=True)
                print(json.dumps(dict(event='done',job=job['id'],time=utc())),flush=True)
            except BaseException as error:
                (d/'FAILED').write_text(str(error)+'\n');failed.append(dict(job=job['id'],error=str(error)));stop.set()
                raise
            finally:(d/'CLAIM').unlink(missing_ok=True);status()
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(worker,i) for i in range(a.workers)]
            for future in futures:future.result()
    finally:
        interrupt(None,None);status()
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
