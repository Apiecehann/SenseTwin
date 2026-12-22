"""Offline runtime inventory. The data files have a separate, immutable catalog."""
import json
import os
import sys
from paths import ASSETS, CODE, ROOT, file_sha256

INVENTORY=ROOT/"inventory.json"
LOCK=CODE/"assets.lock.json"


def snapshot():
    items={}
    for p in sorted(ASSETS.rglob("*")):
        key=str(p.relative_to(ASSETS))
        if p.is_symlink():
            if key=="tracks/a500_JMD70oT3" and os.readlink(p)=="A/acoustics":
                continue
            if key not in ("python/train/bin/python","python/sim/bin/python"):
                raise RuntimeError(f"External dependency {p}")
            continue
        if p.is_file():
            items[key]=file_sha256(p)
    return items


def verify(full=True):
    if os.readlink(ASSETS/"tracks/a500_JMD70oT3")!="A/acoustics":
        raise RuntimeError("Audio runtime binding")
    record=json.loads(LOCK.read_bytes())
    if file_sha256(INVENTORY)!=record["inventory"]:
        raise RuntimeError("Runtime inventory drift")
    items=json.loads(INVENTORY.read_bytes())
    if full:
        found=snapshot()
        if items!=found:
            raise RuntimeError("Asset drift "+str(list(sorted(set(items.items())^set(found.items())))[:3]))
    else:
        for key,expected in items.items():
            p=ASSETS/key
            if not p.is_file() or p.is_symlink():
                raise FileNotFoundError(p)
            if (p.suffix in (".py",".sh",".json",".so",".npz") or key.startswith("mini/refs/")) and not key.startswith("python/"):
                if file_sha256(p)!=expected:
                    raise RuntimeError("Runtime drift "+key)
    for tier in ("omni7","reserve"):
        p=ASSETS/"tracks/O/benchmark"/tier
        for origin,copy in [("env5.sh",p/"env5.sh"),("standard.sh",p.parent/"standard/env2.sh")]:
            if file_sha256(CODE/origin)!=file_sha256(copy):
                raise RuntimeError("Omni launcher mismatch")
    print("verified",len(items),"runtime assets",flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--inventory"]:
        with INVENTORY.open("x") as f:
            json.dump(snapshot(),f,sort_keys=True,indent=1)
        print(file_sha256(INVENTORY))
    elif sys.argv[1:] in ([],["--quick"]):
        verify(full=len(sys.argv)==1)
    else:
        raise SystemExit("usage: lock.py [--quick | --inventory]")
