#!/usr/bin/env python3
"""Build the native PBR acoustic libraries with CMake.

The SDT-free principled kernel is the only target the renderer needs; pass
``--sdt`` together with the SDT include and object paths to also build the
liquid and friction bridge.
"""
from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = (REPO_ROOT / "sensetwin" / "sensors" / "audio"
              / "pbr_engine" / "native")
KERNEL_TARGET = "pbr_principled"
BRIDGE_TARGET = "pbr_sdt"
KERNEL_EXPORTS = ("sdt_pbr_render_principled_impacts",
                  "sdt_pbr_render_principled_impacts_quad",
                  "sdt_pbr_render_principled_impacts_quad_listener",
                  "sdt_pbr_render_principled_bank_from_pulses",
                  "sdt_pbr_render_principled_bank_from_tracks")
# The bridge also contains the kernel, so the Python renderer opens it alone.
BRIDGE_EXPORTS = KERNEL_EXPORTS + ("sdt_pbr_render_fluid_stir",
                                   "sdt_pbr_render_lugre_friction")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path,
                    default=REPO_ROOT / "build" / "native")
    ap.add_argument("--config", default="Release")
    ap.add_argument("--sdt", action="store_true",
                    help="also build the SDT-backed bridge")
    ap.add_argument("--sdt-include", default="")
    ap.add_argument("--sdt-objects", default="")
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


def verify(lib_path: Path, symbols) -> None:
    lib = ctypes.CDLL(str(lib_path))
    missing = [symbol for symbol in symbols if not hasattr(lib, symbol)]
    if missing:
        raise RuntimeError(f"{lib_path} is missing exports: {missing}")


def main(argv=None) -> int:
    args = parse_args(argv)
    if shutil.which("cmake") is None:
        print("cmake is required", file=sys.stderr)
        return 2
    _clean(args)
    _build(args)
    _report(args, KERNEL_TARGET, KERNEL_EXPORTS)
    if args.sdt:
        _report(args, BRIDGE_TARGET, BRIDGE_EXPORTS)
    return 0


def _clean(args) -> None:
    if args.clean and args.build_dir.exists():
        shutil.rmtree(args.build_dir)


def _build(args) -> None:
    subprocess.run(_configure(args), check=True)
    subprocess.run(["cmake", "--build", str(args.build_dir), "--config",
                    args.config], check=True)


def _configure(args) -> list[str]:
    command = ["cmake", "-S", str(NATIVE_DIR), "-B", str(args.build_dir),
               f"-DCMAKE_BUILD_TYPE={args.config}"]
    options = _sdt_options(args)
    return command + [f"-D{key}={value}" for key, value in options.items()
                      if value]


def _sdt_options(args) -> dict[str, str]:
    return {
        "PBR_BUILD_SDT_BRIDGE": "ON" if args.sdt else "",
        "PBR_SDT_INCLUDE_DIRS": args.sdt_include,
        "PBR_SDT_LIBRARIES": args.sdt_objects,
    }


def _report(args, name: str, symbols) -> None:
    library = library_path(args.build_dir, name)
    verify(library, symbols)
    print(f"[BUILD PASS] {library}")


if __name__ == "__main__":
    raise SystemExit(main())
