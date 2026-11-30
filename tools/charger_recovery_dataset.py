"""Collect 30 direct and 70 recovery demonstrations after validating the three pilots."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.audit_charger_recovery import audit_attempt,merge

PILOTS={'direct':20381001,'probe':20381002,'takeover':20381629}
TARGET={'direct':30,'probe':54,'double':15,'takeover':1}


def write(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def accept(folder):
    marker=folder/'accepted.json'
    if marker.exists():
        return json.loads(marker.read_text())
    result=audit_attempt(folder)
    write(marker,result)
    return result


def attempt(root,kind,seed,slot,*,pilot=False):
    folder=root/('pilot' if pilot else 'attempts')/f'{kind}-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    base=folder
    for retry in range(4):
        summary=next((folder/'runs').rglob('summary.json'),None)
        error='ovrtx' if (folder/'renderer-startup.json').exists() else ''
        if summary:
            error=json.loads(summary.read_text()).get('error',error)
        if 'ovrtx' not in error.lower(): break
        folder=base.parent/f'{base.name}-renderer-retry-{retry+1}'
        folder.mkdir(parents=True,exist_ok=True)
    if (folder/'accepted.json').is_file():
        return accept(folder)
    if (folder/'rejected.json').is_file():
        return None
    if not (folder/'actions.csv').exists():
        cmd=[sys.executable,'-u','tools/collect_charger_recovery.py','--output',str(folder),
             '--kind',kind,'--seed',str(seed)]
        affinity=sorted(os.sched_getaffinity(0))
        start=(slot*6) % max(1,len(affinity)-5)
        cores=','.join(str(c) for c in affinity[start:start+6])
        with (folder/'run.log').open('w') as log:
            proc=subprocess.run(['taskset','-c',cores,*cmd],stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            message=(folder/'run.log').read_text(errors='replace')[-1800:]
            if 'Traceback' in message and not any(word in message for word in ('[ovrtx]','ovrtx step','No episodes','no episodes','no completed','no closed','closed episodes','no episode')):
                raise RuntimeError(f'Collection exited {proc.returncode} at {folder}: {message}')
    try:
        return accept(folder)
    except ValueError as exc:
        write(folder/'rejected.json',dict(seed=seed,kind=kind,reason=str(exc)))
        print('rejected',folder,str(exc),flush=True)
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--pilot-only',action=argparse.BooleanOptionalAction,default=False,help='Verify the original pilot attempts only')
    args=parser.parse_args()
    root=args.output
    if not 1<=args.workers<=4:
        parser.error('Use 1 to 4 independent workers')
    accepted=[]
    for kind,seed in PILOTS.items():
        original=root/'pilot'/f'{kind}-{seed}'
        try:
            result=accept(original)
        except ValueError as exc:
            if args.pilot_only:
                raise
            print('initial pilot rejected',kind,str(exc),flush=True)
            result=None
            for retry in range(13):
                # Retry on distinct training layouts; the historical benchmark stays sealed.
                candidate=seed if retry==0 else 20471000+100*list(PILOTS).index(kind)+retry
                if retry==0 and 'ovrtx' not in str(exc).lower(): continue
                result=attempt(root,kind,candidate,0,pilot=True)
                if result: break
            if not result:
                raise RuntimeError(f'No verified pilot for {kind}')
        accepted.append(result)
    write(root/'pilot-audit.json',accepted)
    if args.pilot_only: return
    counts={k:sum(r['kind']==k for r in accepted) for k in TARGET}
    assigned={k:0 for k in TARGET}
    def progress():
        write(root/'progress.json',dict(accepted=len(accepted),counts=counts,workers=args.workers,
                                       updated=time.time(),accepted_seeds=[r['seed'] for r in accepted]))
    progress()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        for slot in range(args.workers):
            pending[slot]=None
        while len(accepted)<sum(TARGET.values()):
            for slot in pending:
                if pending[slot] is not None: continue
                remaining={k:TARGET[k]-counts[k]-sum(f is not None and f[0]==k for f in pending.values()) for k in TARGET}
                kind=max(remaining,key=remaining.get)
                if remaining[kind]<=0:continue
                if assigned[kind]>=5*TARGET[kind]+12:
                    raise RuntimeError(f'Exceeded collection attempt budget for {kind}')
                seed=20481000+1000*list(TARGET).index(kind)+assigned[kind]
                assigned[kind]+=1
                pending[slot]=(kind,pool.submit(attempt,root,kind,seed,slot))
            finished=next(as_completed([f[1] for f in pending.values() if f]))
            slot=next(i for i,f in pending.items() if f and f[1] is finished)
            kind=pending[slot][0];pending[slot]=None
            result=finished.result()
            if result:
                accepted.append(result);counts[kind]+=1;progress()
                print('accepted',len(accepted),kind,result['seed'],flush=True)
    if not (root/'audit.json').exists():
        merge(sorted(accepted,key=lambda r:r['seed']),root)


if __name__=='__main__':
    main()
