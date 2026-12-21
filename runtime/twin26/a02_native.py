"""Apply the held-start delta in a private copy. Never edit the sealed R1 assets."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from paths import CODE, ROOT, TRACKS, file_sha256

PATCH = '1392a6d5cfb1f1e2abb6969484d4c7c1c452919e9a741f2adb618abd161802d2'
RESULT = 'f3cf4e2de49dfb4c7db9ce64e0c8991cb8da967c6d8358b5f89ac3e3f008b3ee'


def prepare():
    base = TRACKS['A']
    patch = CODE/'a02.patch'
    outputs = CODE/'a02-native.json'
    inventory = ROOT/'inventory.json'
    if (file_sha256(patch) != PATCH or file_sha256(outputs) != RESULT or
            file_sha256(inventory) != json.loads((CODE/'assets.lock.json').read_bytes())['inventory']):
        raise ValueError('Audio overlay or base inventory changed')
    parent = ROOT/'work'/('tracks-'+PATCH[:12])
    parent.mkdir(exist_ok=True,parents=True)
    alias = parent/'a500_JMD70oT3'
    try:
        alias.symlink_to(base/'acoustics')
    except FileExistsError:
        if alias.readlink()!=base/'acoustics':
            raise ValueError('Wrong A04 microphone binding')
    target = parent/'A'
    folders = ('api','work')
    shared = ('code','lib','acoustics','audio_recheck_1217')
    expected = {k.removeprefix('tracks/A/'):v for k,v in json.loads(inventory.read_bytes()).items()
                if k.startswith(('tracks/A/api/','tracks/A/work/'))}
    expected.update(json.loads(outputs.read_bytes()))

    def verify(path):
        if path.is_symlink() or any((path/k).readlink()!=base/k for k in shared):
            raise ValueError('Wrong native runtime binding')
        actual = {}
        for folder in folders:
            for f in (path/folder).rglob('*'):
                if f.is_symlink():
                    raise ValueError(f)
                if f.is_file():
                    actual[f.relative_to(path).as_posix()] = file_sha256(f)
        if actual != expected:
            raise ValueError('Audio native runtime drift '+str(list(set(actual.items())^set(expected.items()))[:2]))

    if not target.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp)/'A'
            for folder in folders:
                shutil.copytree(base/folder,stage/folder)
            for name in shared:
                (stage/name).symlink_to(base/name)
            for name in json.loads(outputs.read_bytes()):
                file = stage/name
                file.write_bytes(file.read_bytes().replace(b"\r\n",b"\n"))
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
