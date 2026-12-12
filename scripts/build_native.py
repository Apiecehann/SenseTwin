#!/usr/bin/env python3
"""Build native PBR libraries through CMake and verify their generic ABI."""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = (REPO_ROOT / "sensetwin" / "sensors" / "audio"
              / "pbr_engine" / "native")
KERNEL_TARGET = "pbr_principled"
BRIDGE_TARGET = "pbr_sdt"
KERNEL_EXPORTS = ("sdt_pbr_run_jobs",)
BRIDGE_EXPORTS = KERNEL_EXPORTS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path,
                    default=REPO_ROOT / "build" / "native")
    ap.add_argument("--config", default="Release")
    ap.add_argument("--sdt", action="store_true",
                    help="also build the SDT-backed bridge")
    ap.add_argument("--sdt-include", default="")
    ap.add_argument("--sdt-objects", default="")
    ap.add_argument("--tbb-prefix", default="",
                    help="oneTBB installation prefix")
    ap.add_argument("--tbb-dir", default="",
                    help="directory containing TBBConfig.cmake")
    ap.add_argument("--without-tbb", action="store_true",
                    help="build the serial baseline")
    ap.add_argument("--clean", action="store_true")
    return ap.parse_args(argv)


def library_path(build_dir: Path, name: str) -> Path:
    for candidate in _library_candidates(build_dir, name):
        if _is_library(candidate):
            return candidate
    raise FileNotFoundError(f"built library {name} not found in {build_dir}")


def _is_library(candidate: Path) -> bool:
    return candidate.suffix in {".dll", ".so", ".dylib"} and candidate.is_file()


def _library_candidates(build_dir: Path, name: str):
    yield build_dir / f"{name}.dll"
    yield build_dir / f"lib{name}.so"
    yield build_dir / f"lib{name}.dylib"
    yield from build_dir.rglob(f"*{name}*")


def _export_inventory(lib_path: Path) -> set[str]:
    dumpbin = shutil.which("dumpbin")
    if dumpbin:
        return _dumpbin_exports(dumpbin, lib_path)
    nm = shutil.which("nm")
    if nm:
        return _nm_exports(nm, lib_path)
    return set()


def _dumpbin_exports(dumpbin: str, lib_path: Path) -> set[str]:
    output = subprocess.check_output(
        [dumpbin, "/exports", str(lib_path)], text=True)
    return set(re.findall(r"^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)",
                          output, re.MULTILINE))


def _nm_exports(nm: str, lib_path: Path) -> set[str]:
    output = subprocess.check_output(
        [nm, "-D", "--defined-only", str(lib_path)], text=True)
    return {name for _kind, name in re.findall(r"\b(T|W)\s+(\S+)", output)}


def verify(lib_path: Path, symbols=KERNEL_EXPORTS) -> set[str]:
    lib = ctypes.CDLL(str(lib_path))
    missing = [symbol for symbol in symbols if not hasattr(lib, symbol)]
    if missing:
        raise RuntimeError(f"{lib_path} is missing exports: {missing}")
    inventory = _export_inventory(lib_path)
    exports = inventory or {symbol for symbol in symbols
                            if hasattr(lib, symbol)}
    if exports and exports != set(symbols):
        raise RuntimeError(f"{lib_path} has unexpected exports: {exports}")
    return exports


def main(argv=None) -> int:
    args = parse_args(argv)
    if shutil.which("cmake") is None:
        print("cmake is required", file=sys.stderr)
        return 2
    _clean(args)
    _build(args)
    _report(args, KERNEL_TARGET)
    if args.sdt:
        _report(args, BRIDGE_TARGET)
    return 0


def _clean(args) -> None:
    if args.clean and args.build_dir.exists():
        shutil.rmtree(args.build_dir)


def _build(args) -> None:
    subprocess.run(_configure(args), check=True)
    subprocess.run(["cmake", "--build", str(args.build_dir), "--config",
                    args.config], check=True)
    if not args.without_tbb:
        _stage_tbb(args)


def _configure(args) -> list[str]:
    command = ["cmake", "-S", str(NATIVE_DIR), "-B", str(args.build_dir),
               f"-DCMAKE_BUILD_TYPE={args.config}"]
    options = _build_options(args)
    return command + [f"-D{key}={value}" for key, value in options.items()
                      if value]


def _build_options(args) -> dict[str, str]:
    options = {
        "PBR_ENABLE_TBB": "OFF" if args.without_tbb else "ON",
        "PBR_BUILD_SDT_BRIDGE": "ON" if args.sdt else "OFF",
        "PBR_SDT_INCLUDE_DIRS": args.sdt_include,
        "PBR_SDT_LIBRARIES": args.sdt_objects,
        "TBB_DIR": args.tbb_dir,
    }
    if args.tbb_prefix:
        options["CMAKE_PREFIX_PATH"] = args.tbb_prefix
    return options


def _stage_tbb(args) -> None:
    if os.name != "nt":
        return
    destination = library_path(args.build_dir, KERNEL_TARGET).parent
    for directory in _runtime_directories(args):
        for runtime in directory.glob("tbb*.dll"):
            shutil.copy2(runtime, destination)


def _runtime_directories(args):
    prefix = _tbb_prefix(args)
    candidates = [prefix / "bin"] if prefix else []
    paths = os.environ.get("PATH", "").split(os.pathsep)
    return candidates + [Path(path) for path in paths if path]


def _tbb_prefix(args) -> Path | None:
    if args.tbb_prefix:
        return args.tbb_prefix
    value = os.environ.get("TBBROOT")
    return Path(value) if value else None


def _report(args, name: str) -> None:
    library = library_path(args.build_dir, name)
    exports = verify(library)
    print(f"[BUILD PASS] {library} exports={sorted(exports)}")


if __name__ == "__main__":
    raise SystemExit(main())
