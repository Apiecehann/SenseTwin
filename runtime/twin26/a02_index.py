"""Only open a complete and sealed 100-episode A02 dataset for training."""
import json
from pathlib import Path


def sealed_train(root, sha):
    dest=root/"sealed"
    if not (dest/"sealed.json").is_file():
        raise ValueError("A02 is pending final acceptance")
    pins=json.loads((dest/"sealed.json").read_bytes())
    def verified(file):
        if pins[str(file)]!=sha(file):
            raise ValueError("Changed A02 evidence "+file.name)
        return json.loads(file.read_bytes())
    report=verified(dest/"summary.json")
    lock=verified(root/"lock.json")
    plan=verified(dest/"plan.json")
    shards=verified(dest/"A02.json")
    if (report["protocol"]!=lock["protocol"] or lock["protocol"]!="A02-RoundHeld-3Goals-v1"
            or report["lock"]!=sha(root/"lock.json") or report["train"]!=100 or report["validation"]!=0
            or len(shards)!=100 or len(plan["train"])!=100 or len({s["seed"] for s in shards})!=100):
        raise ValueError("A02 incomplete or wrong protocol")
    if (sha(root/"lock.json")!=LOCK or report['accepted_by_goal']!={'1':34,'2':33,'3':33}
            or report['hits']!=199 or report['test_layouts_only']!=50
            or [(r['seed'],r['group']) for r in plan['test']]!=[(10000+i,1+i%3) for i in range(50)]):
        raise ValueError('Wrong A02 protocol lock or goal distribution')
    rows=[]
    for i,(row,shard) in enumerate(zip(plan["train"],shards,strict=True)):
        f=root/"work/Audio48_ProdRC3/Twin26/A02/train"/f"{i:04d}.h5"
        seed=row["seed"]
        if (type(seed)!=int or row['index']!=i or row['code']!='A02' or not shard['reset']
                or shard['rate']!=48000 or shard['spp']!=8 or seed!=shard["seed"] or seed in range(10000,10050) or shard["code"]!="A02"
                or row["group"]!=1+i%3 or row["group"]!=shard["target"]
                or row["split"]!="train" or shard["split"]!="train" or not shard["all_equal"]
                or Path(shard["file"])!=f or not f.is_file() or f.is_symlink()):
            raise ValueError(("A02 training membership",i))
        rows.append((f,shard["sha256"],[seed]))
    return pins[str(dest/"A02.json")],rows


PROTOCOL = "A02-RoundHeld-3Goals-v1"
LOCK = "84d64f28aeabee9bb137e1613e3be65134181842c5e83076bf11e6cf36ddfddc"
PREVIEW = "cb103fcc720f2e489f4d33b6ee69db36007fa2f1b07dfb81868a76ec4fafeb61"
GOALS = ["1","2","3"]


def preview(root, sha):
    """Pinned migration sample for parity only. Never returned by sources()."""
    path = root/'migration.json'
    if sha(path)!=PREVIEW or sha(root/'lock.json')!=LOCK:
        raise ValueError('Unknown A02 migration')
    rows = {}
    for item in json.loads(path.read_bytes()):
        i = item['slot']
        f = root/'work/Audio48_ProdRC3/Twin26/A02/train'/f'{i:04d}.h5'
        if (not item['identical_samples'] or item['goal']!=1+i%3 or not f.is_file()
                or f.is_symlink() or item['seed'] in range(10000,10050)):
            raise ValueError('Invalid A02 migration member')
        rows[f] = item
    if len(rows)!=14:
        raise ValueError('Incomplete A02 migration snapshot')
    return rows


def instruction(goal):
    if goal not in GOALS:
        raise ValueError('Invalid A02 goal')
    return f"Pour exactly {goal} steel bead{'s' if goal!='1' else ''} into the receiving cup."


def check_metadata(manifest, meta, goal):
    if (manifest['source']['task_id']!='aud_02_steel_bead_dosing'
            or manifest['source']['task_version']!=PROTOCOL
            or manifest['sim2real_contract']['collection_split']!='train'
            or meta['goal']!=goal or meta['instruction']!=instruction(goal)
            or meta['goal_onehot']!=[float(str(i)==goal) for i in range(1,5)]):
        raise ValueError('Wrong A02 task, split, instruction or goal')
