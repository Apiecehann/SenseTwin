"""Re-audit a completed group with no feature directory and no training shards."""
import argparse
from pathlib import Path

from deployment import audit
from task_cache import load, sha, digest, require


def verify_group(root, *, allow_smoke=False, expected_sha=None, live=True):
    root = Path(root)
    complete = root/'complete.json'
    require(not (root/'features').exists(), 'Cache still present')
    require(expected_sha in (None,sha(complete)), 'Wrong release digest')
    result = load(complete)
    manifest = load(root/'manifest.json')
    plan = load(root/'plan.json')
    require(result['plan']==plan and plan['variants']==list(manifest['recipes']), 'Task group mismatch')
    require(sha(root/'manifest.json')==result['manifest_sha256'] and
            result['cache_sha256']==digest(manifest), 'Changed cache description')
    require(plan['demos']==len(manifest['episodes'])==100 and
            result['frames']==manifest['frames']==sum(e['length'] for e in manifest['episodes']),
            'Episode count or lengths changed')
    require(plan['steps']==(8 if plan['scope']=='smoke' else 100000)
            and (allow_smoke or plan['scope']=='train'), 'Unexpected run scope')
    require(result['before']==load(root/'verified.json'), 'Changed commit receipt')
    hashes = set()
    for name,before,after in zip(plan['variants'],result['before'],result['after'],strict=True):
        out = root/name
        require(sha(out/'training.json')==result['training_sha256'][name], 'Changed training record')
        doc = load(out/'training.json')
        cfg = doc['config']
        require(all(cfg[k]==v for k,v in plan.items()) and cfg['recipe']==manifest['recipes'][name]
                and doc['completed']==plan['steps'], 'Policy recipe differs from run')
        require(cfg['probe_sha256']==sha(root/'probe.pt') and sha(out/'policy.pt')==doc['sha256'],
                'Changed probe or policy')
        require(before==load(out/'before.json') and after==load(out/'after.json') and
                before['pid']!=after['pid'] and not before['after_cleanup'] and after['after_cleanup'],
                'Invalid reload sequence')
        hashes.add(cfg['sample_sha256'])
        for item in (before,after):
            require(item['variant']==name and item['cache_sha256']==cfg['cache_sha256']==result['cache_sha256']
                    and item['policy_sha256']==doc['sha256'] and item['sample_sha256']==cfg['sample_sha256']
                    and item['max_abs']==0 and item['steps']==plan['steps'], 'Replay receipt mismatch')
        if live:
            test = audit(root,name,after=True,allow_smoke=allow_smoke)
            require(dict(test,pid=after['pid'])==after, 'Raw replay mismatch')
    require(len(hashes)==1,'Different sampling across configurations')
    print('PASS',sha(complete),plan['scope'],plan['variants'],result['frames'],'live',live)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--allow-smoke',action='store_true')
    parser.add_argument('--sha256')
    parser.add_argument('--metadata-only',action='store_true')
    args = parser.parse_args()
    verify_group(args.root,allow_smoke=args.allow_smoke,expected_sha=args.sha256,live=not args.metadata_only)
