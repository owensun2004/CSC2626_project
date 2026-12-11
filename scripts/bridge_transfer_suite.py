"""Stream completed local prerequisites to Fir and mirror training results back.

Artifacts arrive before DONE markers. Site ownership is fixed in the plan, so a
mirror never permits a duplicate launch on the other machine. The bridge checks
Slurm alongside markers and records progress until all 272 jobs are complete.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
REMOTE='/scratch/kutyash/CSC2626_project/transfer_suite_v1'
SOCKET='/tmp/codex-cluster-ssh/fir'
GROUP='transfer_suite_v1'


def now():return datetime.now(timezone.utc).isoformat()


def ssh(command):
    return subprocess.run(['ssh','-S',SOCKET,'-o','BatchMode=yes','-o','ConnectTimeout=20','fir',command],text=True,capture_output=True,timeout=90,check=True).stdout


def rsync(args):
    subprocess.run(['rsync','-a','--timeout=90','-e',f'ssh -S {SOCKET} -o BatchMode=yes',*args],cwd=ROOT,check=True,timeout=180)


def main():
    os.chdir(ROOT)
    plan=ROOT/'experiments'/GROUP;m=json.loads((plan/'manifest.json').read_text())
    jobs=m['jobs'];byid={j['id']:j for j in jobs}
    mon=ROOT/'runs_gpu'/GROUP/'monitor';mon.mkdir(parents=True,exist_ok=True)
    claim=mon/'BRIDGE_CLAIM'
    with claim.open('x') as f:json.dump(dict(pid=os.getpid(),time=now()),f)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    sent=set();errors=0
    try:
        while True:
            try:
                completed=[j for j in jobs if j['kind']!='ppo' and (ROOT/j['out']/'DONE').exists() and j['id'] not in sent]
                artifacts=[];markers=[]
                for j in completed:
                    folder=ROOT/j['out'];markers.append(str((folder/'DONE').relative_to(ROOT)))
                    artifacts.extend(str(p.relative_to(ROOT)) for p in folder.iterdir() if p.is_file() and p.name not in ['DONE','CLAIM','FAILED','log.txt'])
                if completed:
                    (mon/'upload-artifacts.txt').write_text('\n'.join(artifacts)+'\n')
                    (mon/'upload-done.txt').write_text('\n'.join(markers)+'\n')
                    rsync(['--files-from='+str(mon/'upload-artifacts.txt'),'./',f'fir:{REMOTE}/'])
                    rsync(['--files-from='+str(mon/'upload-done.txt'),'./',f'fir:{REMOTE}/'])
                    sent.update(j['id'] for j in completed)
                rsync(['--include=*/','--include=*.json','--include=*.csv','--include=DONE','--include=FAILED','--include=CLAIM',
                       '--include=FIR_SMOKE_DONE','--exclude=*',f'fir:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                queue=ssh("squeue -u kutyash -h -o '%i %T %M %j %R'")
                (mon/'fir-squeue.txt').write_text(queue)
                counts={}
                for kind in ['source_vae','source_bc','adapt_bc','adapt_vae','ppo']:
                    selected=[j for j in jobs if j['kind']==kind]
                    counts[kind]=dict(planned=len(selected),done=sum((ROOT/j['out']/'DONE').exists() for j in selected),
                                      running=sum((ROOT/j['out']/'CLAIM').exists() and not (ROOT/j['out']/'DONE').exists() for j in selected),
                                      failed=[j['id'] for j in selected if (ROOT/j['out']/'FAILED').exists() and not (ROOT/j['out']/'DONE').exists()])
                fir_jobs=[j for j in jobs if j['kind']=='ppo' and j['study']=='demo_efficiency']
                if all((ROOT/j['out']/'DONE').exists() for j in fir_jobs) and not (mon/'FIR_POOLS_RETIRED').exists():
                    ssh("cd "+REMOTE+" && .venv/bin/python -c 'import json,subprocess; from pathlib import Path; r=json.loads(Path(\"runs_gpu/transfer_suite_v1/monitor/slurm_submission.json\").read_text()); subprocess.run([\"scancel\",r[\"mig_pool\"],r[\"full_pool\"]],check=False)'")
                    (mon/'FIR_POOLS_RETIRED').write_text(now()+'\n')
                status=dict(time=now(),counts=counts,sent_prerequisites=len(sent),slurm=queue.splitlines(),bridge_pid=os.getpid(),errors=errors)
                tmp=mon/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(mon/'status.json')
                subprocess.run([sys.executable,'-m','latact.transfer_suite','summarize'],cwd=ROOT,check=True,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=90)
                subprocess.run([sys.executable,'scripts/plot_transfer_suite.py'],cwd=ROOT,check=True,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=90)
                if all(v['done']==v['planned'] for v in counts.values()):
                    rsync(['--exclude=monitor/','--exclude=smoke/',f'fir:{REMOTE}/runs_gpu/{GROUP}/',f'runs_gpu/{GROUP}/'])
                    subprocess.run([sys.executable,'scripts/finalize_transfer_suite.py'],cwd=ROOT,check=True)
                    (mon/'STOP_CHECKINS').write_text(now()+'\n')
                    (mon/'DONE').write_text(now()+'\n')
                    record=ROOT/'logs/transfer-suite-launch.json';r=json.loads(record.read_text());r.update(status='complete',finished_utc=now());record.write_text(json.dumps(r,indent=2)+'\n')
                    print('All 272 planned jobs complete',flush=True);return
                print(json.dumps(dict(time=now(),counts=counts)),flush=True)
            except Exception as e:
                errors+=1;print(json.dumps(dict(time=now(),error=str(e),errors=errors)),flush=True)
                (mon/'bridge-error.json').write_text(json.dumps(dict(time=now(),error=str(e),errors=errors)))
            time.sleep(60)
    finally:claim.unlink(missing_ok=True)


if __name__=='__main__':main()
