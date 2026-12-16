"""Materialize only the pinned inputs for the current Twin26 task runners."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/twin26/task_files.lock.json"


def materialize(report, target, groups):
    files = json.loads(LOCK.read_text(encoding="utf-8"))
    # Visual-only inputs have their own lock. Updating a mesh does not invalidate
    # the historical expert receipts or the underlying physics source lock.
    visuals = json.loads(LOCK.with_name("visuals.lock.json").read_text(encoding="utf8"))
    if files.keys() & visuals.keys():
        raise ValueError("A studio asset cannot replace expert inputs")
    files.update(visuals)
    wheel = next(v[0] for k, v in files.items() if "A01-Continuous/dist/" in k)
    archives = {"@wheel": wheel, "@stream": files["audio/stream.whl"][0]}
    for name, (source, *hashes) in files.items():
        if name.split("/")[0] not in groups:
            continue
        prefix, _, entry = source.partition("/")
        if prefix in archives:
            with ZipFile(report / archives[prefix]) as z:
                data = z.read(entry)
        elif prefix == "@repo":
            data = (ROOT / entry).read_bytes().replace(b"\r\n", b"\n")
        else:
            data = (report / source).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[0]:
            raise ValueError(f"Source fingerprint mismatch for {source}")
        if len(hashes) == 2:
            # Both support modules must import the single A02-Iteration-7 build.
            data = re.sub(br'(?m)^sys\.path\.insert\(0, str\(next\(\(ROOT / "dist".*$',
                          b"# Use the calling A02 build.", data)
            if hashlib.sha256(data).hexdigest() != hashes[1]:
                raise ValueError(f"Adapter fingerprint mismatch for {name}")
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != data:
                raise FileExistsError(path)
        else:
            path.write_bytes(data)


def prepare_optics(report: Path, target: Path):
    """Materialize the compact, pinned optical simulator bundle outside the checkout."""
    lock = json.loads(LOCK.with_name("optics.lock.json").read_text(encoding="utf8"))
    for name, expected in lock.items():
        if name == "g1-ws.npz":
            source = report / "temp/t02-20261214/xensim-isolated-py39/Lib/site-packages/xensim/assets/fem" / name
        elif name.startswith("s30_tacex_sim/"):
            source = report / "temp/s30-check-1216" / name
        else:
            source = report / "Twin26-Team-20261213" / name
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Optics fingerprint mismatch for {source}")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != data:
                raise FileExistsError(dest)
        else:
            with dest.open("xb") as f:
                f.write(data)


def compile_extensions(root):
    import mujoco

    if mujoco.__version__ != "3.12.0":
        raise ValueError("Use the MuJoCo 3.12.0 interpreter for the default simulator")
    py_mj = Path(mujoco.__file__).parent
    modules = [
        ("O01/fm/camera.cpp", None),
        ("O02/depth-v4-1/step.cpp", root / "mj337/mujoco"),
        ("O03/fm-v5/sim_source/step.c", py_mj),
        ("O05/retry-v1/loop.cpp", py_mj),
    ]
    for name, lib in modules:
        file = root / "team/tasks" / name
        flags = ["gcc"] if file.suffix == ".c" else ["g++", "-std=c++17"]
        if name.startswith("O02/"):
            flags.append("-ffp-contract=off")
        flags.extend(["-O3", "-fPIC", "-shared", str(file)])
        if lib:
            flags.extend([f"-I{lib}/include", str(next(lib.glob("libmujoco.so.*"))),
                          f"-Wl,-rpath,{lib}", "-lm"])
        subprocess.run([*flags, "-o", str(file.with_suffix(".so"))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Parent of Twin26-Team-20261213 and Audio Engine V2")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--group", action="append", choices=["native", "geometry", "audio", "team"])
    parser.add_argument("--compile", action="store_true", help="Build Linux simulation extensions")
    parser.add_argument("--optics", type=Path, help="Also prepare the optical simulation bundle")
    args = parser.parse_args()
    if args.optics:
        if not args.report:
            parser.error("--optics needs --report")
        prepare_optics(args.report.resolve(), args.optics.resolve())
    target = args.root.resolve()
    groups = args.group or ["native", "geometry", "audio", "team"]
    if args.report:
        materialize(args.report.resolve(), target, groups)
    if args.compile:
        compile_extensions(target)
        if "audio" in groups:
            import twin26_audio

            dest = target / "audio/temp/a500-a01/twin26_audio/libsdt_pbr_fluid.so"
            source = Path(twin26_audio.__file__).with_name(dest.name).resolve(strict=True)
            if not dest.exists():
                dest.symlink_to(source)
    sys.path.insert(0, str(ROOT))
    from sensetwin.envs.sim2real_bench.current import verify

    print(verify(target, set(groups)))


if __name__ == "__main__":
    main()
