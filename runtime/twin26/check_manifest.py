"""Train-only metadata audit. No rendering, no test layouts, no model updates."""
import json
from pathlib import Path
import os
import h5py
from paths import sealed_codes

from inputs import HERE, sources, recipe, check_episode, file_sha256


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Invalid task, clock or manifest accepted')


def main():
    report = dict(scope='training metadata only',tasks={},negative_tests=0,
                  inputs_sha256=file_sha256(HERE/'inputs.py'),audit_sha256=file_sha256(Path(__file__)))
    for prefix,ids in [('D',range(1,9)),('T',range(1,9)),('A',range(1,6) if 'A02' in sealed_codes() else (1,3,4,5)),('O',range(1,6))]:
        for j in ids:
            code = f'{prefix}{j:02}'
            cfg = recipe(code)
            digest,rows = sources(code)
            total = 0
            for i,(path,_,keys) in enumerate(rows):
                with h5py.File(path,'r') as h:
                    if len(h)!=len(keys):
                        raise ValueError(f'{path} episode count')
                    for g in h.values():
                        check_episode(g,cfg)
                        total += 1
                        if not i and total==1:
                            other = recipe(prefix+('03' if j==1 else '01'))
                            reject(lambda:check_episode(g,other))
                            reject(lambda:check_episode(g,dict(cfg,dataset='stale')))
                            phase = 'post_action' if cfg['phase']=='pre_action' else 'pre_action'
                            reject(lambda:check_episode(g,dict(cfg,phase=phase)))
                            report['negative_tests'] += 3
            if total!=100:
                raise ValueError(f'{code} expected 100 train demonstrations')
            report['tasks'][code]=dict(count=total,shards=len(rows),manifest=digest)
            print(code,total,len(rows))
    report['episodes']=sum(r['count'] for r in report['tasks'].values())
    report['shards']=sum(r['shards'] for r in report['tasks'].values())
    print(report['episodes'],report['shards'],report['negative_tests'])
    out = Path(os.environ['TWIN26_WORK'])/'manifest_audit.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
