"""Hash the actual source, approved product assets and sampled appearance."""
from functools import lru_cache
import hashlib
import json
from importlib import metadata
from pathlib import Path
import subprocess
from assets.cache import cache_root


@lru_cache(maxsize=8192)
def _hash(path,size,mtime):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def hash_file(path):
    stat=path.stat()
    return _hash(str(path.resolve()),stat.st_size,stat.st_mtime_ns)


def resolved_assets(run_directory):
    """Include physical USD wrappers generated from this episode's parameters."""
    directory=Path(run_directory)
    config=json.loads((directory/'config.json').read_text())
    paths=set()
    def visit(value):
        if isinstance(value,dict):
            for item in value.values():visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
        elif isinstance(value,str) and value.lower().endswith(('.usd','.usda','.usdc','.usdz')):
            path=Path(value)
            if path.is_file():paths.add(path.resolve())
    visit(config)
    return {str(path):hash_file(path) for path in sorted(paths)}


def capture(root,draw):
    root=Path(root);cache=cache_root()
    source={str(p.relative_to(root)):hash_file(p) for name in
            ('assets','control','deps','hardware','recording','runtime','tasks','tools')
            for p in (root/name).rglob('*.py') if '__pycache__' not in p.parts}
    source.update({str(p.relative_to(root)):hash_file(p) for p in (root/'deps').rglob('*.mdl')})
    products=cache/'models/daily-manipulation/products'
    files=[p for p in products.rglob('*') if p.is_file()]
    if draw['task']=='mug':
        files.extend((cache/'models/audio-tabletops/Wood026').glob('*.png'))
    if draw['task']=='towel':
        files.extend((root/'temp/four-tasks/towel-material').glob('*.png'))
    cfg=draw['config']
    files.append(cache/'models/audio-backgrounds'/cfg['background_id']/'Scene.usda')
    for key in ('tabletop_id','curtain_id'):
        name=cfg[key]
        files.extend((cache/'models/audio-tabletops'/name).glob('*.png'))
    versions={}
    for name in ('torch','warp-lang','numpy','scipy','h5py','mujoco','newton','isaaclab','ovrtx'):
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:pass
    return dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                source_sha256=source,asset_sha256={str(p.resolve()):hash_file(p) for p in files},
                package_versions=versions)
