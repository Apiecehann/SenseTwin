"""One source of truth for all four tracks. No imports from experiment folders."""
import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TWIN26_HOME", CODE.parent)).resolve()
ASSETS = ROOT / "assets"
DATA = Path(os.environ.get("TWIN26_DATA", ROOT / "data")).resolve()
TRACKS = {t: ASSETS / "tracks" / t for t in "DTAO"}
MODELS = ASSETS / "models"
MINI = ASSETS / "mini"
DP = ASSETS / "third_party" / "diffusion_policy"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(root, relative):
    r = Path(relative)
    if r.is_absolute() or ".." in r.parts:
        raise ValueError(f"Nonportable path {relative}")
    p = root / r
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


DP_COMMIT = "5ba07ac6661db573af695b419a7947ecb704690f"
CATALOG_SHA = "0ad4724f54cf7b1b2b609ad0c4cdeae84249badd0ba95c78e0ba02f0d46cfce3"
GOAL_SHA = "8cce57b8af468b054fa3bd279757f0de229b11479844817e2c788df0b40a80dd"


A02_ROOT = Path(os.environ.get("TWIN26_A02",ROOT.parent/"a02-three-1221")).resolve()


def sealed_codes():
    if file_sha256(ASSETS/'catalog.json')!=CATALOG_SHA:
        raise ValueError("Changed catalog")
    codes = set(json.loads((ASSETS/'catalog.json').read_bytes()))
    if (A02_ROOT/'sealed/sealed.json').is_file():
        sources("A02")
        codes.add("A02")
    return sorted(codes)


def sources(code):
    if file_sha256(ASSETS/'catalog.json')!=CATALOG_SHA or file_sha256(CODE/'goals.json')!=GOAL_SHA:
        raise ValueError('Changed catalog or goal map')
    if code=='A02':
        from a02_index import sealed_train
        return sealed_train(A02_ROOT,file_sha256)
    plan = json.loads((ASSETS / "catalog.json").read_bytes())
    if code not in plan:
        raise ValueError("No sealed training data for " + code)
    spec = plan[code]
    rows = [(inside(DATA, r["path"]), r["sha256"], r["seeds"]) for r in spec["files"]]
    seeds = [i for _, _, ids in rows for i in ids]
    if len(seeds) != 100 or len(set(seeds)) != 100 or set(seeds).intersection(range(10000,10050)):
        raise ValueError("Invalid train membership " + code)
    return spec["dataset"], rows


def upstream():
    import sys
    manifest = json.loads((ASSETS / "dp.json").read_bytes())
    if manifest["commit"] != DP_COMMIT:
        raise ValueError("Wrong DP revision")
    for key, digest in manifest["files"].items():
        if file_sha256(inside(DP,key)) != digest:
            raise ValueError("Changed DP source " + key)
    sys.path.insert(0,str(DP))
    import diffusion_policy
    if {Path(p).resolve() for p in diffusion_policy.__path__} != {DP/"diffusion_policy"}:
        raise ImportError("Mixed DP checkouts")
    return DP
