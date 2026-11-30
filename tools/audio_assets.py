"""Install hash-verified optional audio sources and build the FluidSound executable."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deps.pins import AUDIO_SOURCES


def install(cache_root=None, build=False):
    for name, spec in AUDIO_SOURCES.items():
        for relative, digest in spec['sha256'].items():
            target = Path('thrid-party') / name / relative
            if target.is_file():
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Existing source differs from pinned data: {target}')
                continue
            if cache_root is not None:
                data = (Path(cache_root) / name / relative).read_bytes()
            else:
                repo = spec['url'].removeprefix('https://github.com/')
                url = f'https://raw.githubusercontent.com/{repo}/{spec["commit"]}/{relative}'
                with urllib.request.urlopen(url, timeout=120) as response:
                    data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'Download/cache checksum mismatch: {name}/{relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f'[ok] {name} {spec["commit"]}', flush=True)
    if build:
        folder = Path('temp/audio-platform/fluid-build')
        subprocess.run(['cmake', '-S', 'thrid-party/FluidSound', '-B', str(folder), '-DCMAKE_BUILD_TYPE=Release'], check=True)
        subprocess.run(['cmake', '--build', str(folder), '-j2'], check=True)
        target = Path('assets/tools/fluid-sound/runFluidSound')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(folder / 'runFluidSound', target)
        print(f'[ok] {target}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--cache-root', type=Path, default=None, help='reuse ObjectFolder/ and FluidSound/ from this directory')
    p.add_argument('--build', action=argparse.BooleanOptionalAction, default=True, help='compile FluidSound using system CMake/Eigen')
    a = p.parse_args(argv)
    install(a.cache_root, a.build)


if __name__ == '__main__':
    main()
