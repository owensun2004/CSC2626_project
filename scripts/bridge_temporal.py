"""Stream temporal-study checkpoints to Fir; mirror metrics and finalize results."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
GROUP='temporal_v1'
REMOTE='/scratch/kutyash/CSC2626_project/temporal_v1'
SOCKET='/tmp/codex-cluster-ssh/fir'


def now():return datetime.now(timezone.utc).isoformat()


def ssh(command):
    return subprocess.run(['ssh','-S',SOCKET,'-o','BatchMode=yes','-o','ConnectTimeout=20','fir',command],text=True,capture_output=True,timeout=90,check=True).stdout


def rsync(args):
    subprocess.run(['rsync','-a','--timeout=90','-e',f'ssh -S {SOCKET} -o BatchMode=yes',*args],cwd=ROOT,check=True,timeout=240)


def main():
    os.chdir(ROOT);plan=ROOT/'experiments'/GROUP
    manifest=json.loads((plan/'manifest.json').read_text());jobs=manifest['jobs']
    owners=json.loads((plan/'ownership.json').read_text())['jobs']
    mon=ROOT/'runs_gpu'/GROUP/'monitor';mon.mkdir(parents=True,exist_ok=True)
    claim=mon/'BRIDGE_CLAIM'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),time=now()),f)
    def interrupted(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    sent=set();errors=0
    try:
        while True:
            try:
                completed=[j for j in jobs if j['kind']!='ppo' and (ROOT/j['out']/'DONE').exists() and j['id'] not in sent]
                if completed:
                    artifacts=[];markers=[]
                    for j in completed:
                        folder=ROOT/j['out'];markers.append(str((folder/'DONE').relative_to(ROOT)))
                        artifacts.extend(str(p.relative_to(ROOT)) for p in folder.iterdir() if p.is_file() and p.name not in ['DONE','FAILED','CLAIM','log.txt'])
                    (mon/'upload-artifacts.txt').write_text('\n'.join(artifacts)+'\n');(mon/'upload-done.txt').write_text('\n'.join(markers)+'\n')
                    rsync(['--files-from='+str(mon/'upload-artifacts.txt'),'./',f'fir:{REMOTE}/'])
                    rsync(['--files-from='+str(mon/'upload-done.txt'),'./',f'fir:{REMOTE}/'])
                    sent.update(j['id'] for j in completed)
                rsync(['--include=*/','--include=*.json','--include=*.csv','--include=DONE','--include=CLAIM','--include=FAILED','--include=FIR_SMOKE_DONE',
                       '--exclude=*',f'fir:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                queue=ssh("squeue -u kutyash -h -o '%i %T %M %j %R'")
                (mon/'fir-squeue.txt').write_text(queue)
                counts={}
                for kind in manifest['counts']:
                    selected=[j for j in jobs if j['kind']==kind]
                    counts[kind]=dict(planned=len(selected),done=sum((ROOT/j['out']/'DONE').exists() for j in selected),
                      running=sum((ROOT/j['out']/'CLAIM').exists() and not (ROOT/j['out']/'DONE').exists() for j in selected),
                      failed=[j['id'] for j in selected if (ROOT/j['out']/'FAILED').exists() and not (ROOT/j['out']/'DONE').exists()])
                fir_jobs=[j for j in jobs if j['kind']=='ppo' and owners[j['id']]=='fir']
                if fir_jobs and all((ROOT/j['out']/'DONE').exists() for j in fir_jobs) and not (mon/'FIR_POOLS_RETIRED').exists():
                    ssh("cd "+REMOTE+" && .venv/bin/python -c 'import json,subprocess; from pathlib import Path; r=json.loads(Path(\"runs_gpu/temporal_v1/monitor/slurm_submission.json\").read_text()); subprocess.run([\"scancel\",r[\"mig_pool\"],r[\"full_pool\"]],check=False)'")
                    (mon/'FIR_POOLS_RETIRED').write_text(now()+'\n')
                status=dict(time=now(),counts=counts,slurm=queue.splitlines(),bridge_pid=os.getpid(),sent_representations=len(sent),errors=errors)
                tmp=mon/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(mon/'status.json')
                subprocess.run([sys.executable,'-m','latact.temporal','summarize'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL,timeout=120)
                if all(v['done']==v['planned'] for v in counts.values()):
                    rsync(['--exclude=monitor/','--exclude=smoke/',f'fir:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                    subprocess.run([sys.executable,'-m','latact.temporal','finalize'],cwd=ROOT,check=True)
                    (mon/'STOP_CHECKINS').write_text(now()+'\n');(mon/'DONE').write_text(now()+'\n')
                    record=ROOT/'logs/temporal-launch.json';r=json.loads(record.read_text());r.update(status='complete',finished_utc=now());record.write_text(json.dumps(r,indent=2)+'\n')
                    print('All 176 planned training jobs complete; CPU evaluations and policy files collected',flush=True);return
                print(json.dumps(dict(time=now(),counts=counts)),flush=True)
            except Exception as e:
                errors+=1;print(json.dumps(dict(time=now(),error=str(e),errors=errors)),flush=True)
                (mon/'bridge-error.json').write_text(json.dumps(dict(time=now(),error=str(e),errors=errors)))
            time.sleep(60)
    finally:claim.unlink(missing_ok=True)


if __name__=='__main__':main()
