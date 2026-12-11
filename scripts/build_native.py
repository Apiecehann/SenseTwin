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
NATIVE_DIR = REPO_ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine" / "native"
KERNEL_TARGET = "pbr_principled"
BRIDGE_TARGET = "pbr_sdt"
KERNEL_EXPORTS = ("sdt_pbr_render_principled_impacts",
                  "sdt_pbr_render_principled_impacts_quad",
                  "sdt_pbr_render_principled_impacts_quad_listener")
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
    for candidate in (build_dir / f"{name}.dll", build_dir / f"lib{name}.so",
                      build_dir / f"lib{name}.dylib"):
        if candidate.is_file():
            return candidate
    for candidate in build_dir.rglob(f"*{name}*"):
        if candidate.suffix in {".dll", ".so", ".dylib"}:
            return candidate
    raise FileNotFoundError(f"built library {name} not found in {build_dir}")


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
    build_dir = args.build_dir
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    configure = [
        "cmake",
        "-S",
        str(NATIVE_DIR),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={args.config}",
    ]
    if args.sdt:
        configure += ["-DPBR_BUILD_SDT_BRIDGE=ON"]
    if args.sdt_include:
        configure += [f"-DPBR_SDT_INCLUDE_DIRS={args.sdt_include}"]
    if args.sdt_objects:
        configure += [f"-DPBR_SDT_LIBRARIES={args.sdt_objects}"]
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--config",
                    args.config], check=True)
    kernel = library_path(build_dir, KERNEL_TARGET)
    verify(kernel, KERNEL_EXPORTS)
    print(f"[BUILD PASS] {kernel}")
    if args.sdt:
        bridge = library_path(build_dir, BRIDGE_TARGET)
        verify(bridge, BRIDGE_EXPORTS)
        print(f"[BUILD PASS] {bridge}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
