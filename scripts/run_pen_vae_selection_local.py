"""Run queued Pen PPO after the authorized temporal and random-control batches."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from latact.transfer import write_json
from random_vae_pen import temporal_active, gpu_idle, now


def main(plan='experiments/pen_vae_selection_v1',after_local=None):
    os.chdir(ROOT)
    plan=Path(plan);manifest=json.loads((ROOT/plan/'manifest.json').read_text())
    owners=json.loads((ROOT/plan/'ownership.json').read_text())['jobs']
    group=manifest['group'];planned=sum(j['kind']=='ppo' and owners[j['id']]=='local' for j in manifest['jobs'])
    mon=ROOT/'runs_gpu'/group/'monitor';mon.mkdir(parents=True,exist_ok=True)
    claim=mon/'LOCAL_CLAIM'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),time=now()),f)
    try:
        while True:
            random_path=ROOT/'runs_gpu/random_vae_pen_v1/monitor/STOP_CHECKINS'
            previous_done=True
            if after_local:
                previous=ROOT/'runs_gpu'/after_local/'monitor/local-status.json'
                state=json.loads(previous.read_text()) if previous.exists() else {}
                if state.get('phase')=='failed':raise RuntimeError('Previous local batch failed: '+after_local)
                previous_done=state.get('phase')=='complete'
            if previous_done and not temporal_active() and random_path.exists() and gpu_idle():break
            write_json(mon/'local-status.json',dict(phase='waiting_for_prior_local_batches',after_local=after_local,time=now(),pid=os.getpid(),planned_ppo=planned))
            time.sleep(30)
        write_json(mon/'local-status.json',dict(phase='ppo',time=now(),pid=os.getpid(),planned_ppo=planned))
        with (mon/'local-ppo.log').open('a') as log:
            subprocess.run([sys.executable,'scripts/run_transfer_suite.py','--plan',str(plan),
                            '--mode','ppo','--site','local','--workers','2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        write_json(mon/'local-status.json',dict(phase='complete',time=now(),pid=os.getpid(),completed_ppo=planned))
    except BaseException as error:
        write_json(mon/'local-status.json',dict(phase='failed',time=now(),pid=os.getpid(),error=str(error)))
        raise
    finally:claim.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',default='experiments/pen_vae_selection_v1')
    p.add_argument('--after-local');a=p.parse_args();main(a.plan,a.after_local)
