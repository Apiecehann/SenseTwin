"""Update only the A02 vocabulary and timing in the standalone dataset reader."""
import json
from pathlib import Path
import subprocess
import shutil
import tempfile

from paths import ROOT, CODE, ASSETS, file_sha256


PATCH = '849007849c6932f325e23a37e46d4e0b8dd3304dfeb24ff8809f8b218d3a868c'


def prepare():
    base = ASSETS/'reader'
    inventory = ROOT/'inventory.json'
    if file_sha256(inventory)!=json.loads((CODE/'assets.lock.json').read_bytes())['inventory']:
        raise ValueError('Wrong reader inventory')
    expected = {k.removeprefix('reader/'):v for k,v in json.loads(inventory.read_bytes()).items()
                if k.startswith(('reader/configs/','reader/sensetwin/'))}
    expected['sensetwin/learning/twin26/goals.py'] = '49447dba8e00c4c9759850dbd01d626cbbe2c2ed392699607cc0751e441bd82e'
    expected['configs/twin26/tasks_twin26.json'] = '109c48a9f7ab4243ba9b703d4ec5207276339f949954db656f4b24108d98798c'
    expected['sensetwin/learning/twin26/dataset_protocol.py'] = 'f3a4765239e6f0900b9e26ff2df850e2453bc317738e9134bfec4c7972ed0689'
    target = ROOT/'work'/('reader-'+file_sha256(Path(__file__))[:12])
    target.parent.mkdir(parents=True,exist_ok=True)

    def verify(path):
        if path.is_symlink() or (path/'assets').readlink()!=base/'assets':
            raise ValueError('Wrong reader assets')
        actual = {}
        for name in ('sensetwin','configs'):
            for f in (path/name).rglob('*'):
                if f.is_symlink():
                    raise ValueError(f)
                if f.is_file():
                    actual[f.relative_to(path).as_posix()] = file_sha256(f)
        if actual!=expected:
            raise ValueError('Changed Twin26 reader')

    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp)/'reader'
            for name in ('configs','sensetwin'):
                shutil.copytree(base/name,stage/name)
            (stage/'assets').symlink_to(base/'assets')
            patch = CODE/'a02-reader.patch'
            if file_sha256(patch)!=PATCH:
                raise ValueError('Changed A02 reader patch')
            subprocess.run(['patch','-s','--batch','--fuzz=0','-p1','-i',str(patch)],cwd=stage,check=True)
            verify(stage)
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    verify(target)
    return target


if __name__=='__main__':
    print(prepare())
