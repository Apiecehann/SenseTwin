"""Build gate for the optional SDT bridge.

The bridge links SDT, whose sources live outside this repository. Nothing in the
normal build compiles it, and no test opened it, so the bridge shipped broken
and the Python renderer shipped unable to construct at all. This module builds
the bridge against a stub SDT SDK and then constructs the real renderer from the
resulting library.

The stub fixes only the ABI the bridge expects, so the gate proves that the
bridge's own translation units agree with each other and with Python. It cannot
prove compatibility with any particular SDT revision.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fixtures import fixture_library, observation
from golden import assert_matches, render_canaries
from sensetwin.sensors.audio.pbr_engine import (
    PBRAcousticLibrary,
    PBRPhysicalRenderer,
)

ROOT = Path(__file__).resolve().parents[3]
NATIVE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine" / "native"
STUB_DIR = Path(__file__).resolve().parent / "sdt_stub"
BUILD_ROOT = ROOT / "build"
EXPORTS = (
    "sdt_pbr_render_principled_impacts",
    "sdt_pbr_render_principled_impacts_quad",
    "sdt_pbr_render_fluid_stir",
    "sdt_pbr_render_lugre_friction",
)
LIBRARY_SUFFIXES = {".dll", ".so", ".dylib"}
ARCHIVE_SUFFIXES = {".lib", ".a"}

needs_cmake = pytest.mark.skipif(
    shutil.which("cmake") is None,
    reason="cmake is required to build the bridge",
)


def build(target_dir: Path, build_dir: Path, options: list[str]) -> None:
    """Configure and build one CMake project, keeping it incremental."""
    command = ["cmake", "-S", str(target_dir), "-B", str(build_dir), *options]
    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release"],
                   check=True)


def built_library(build_dir: Path, stem: str,
                  suffixes: set[str] = LIBRARY_SUFFIXES) -> Path:
    matches = [
        path for path in build_dir.rglob(f"*{stem}*") if path.suffix in suffixes
    ]
    assert matches, f"{stem} was not built in {build_dir}"
    return sorted(matches)[0]


def test_cmake_lists_every_native_source():
    """Every native source is built, and every built source exists."""
    text = (NATIVE_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    listed = set(re.findall(r"\b\w+\.cpp\b", text))
    on_disk = {path.name for path in NATIVE_DIR.glob("*.cpp")}
    assert listed - on_disk == set(), "CMake builds sources that do not exist"
    assert on_disk - listed == set(), "sources exist that nothing builds"


@pytest.fixture(scope="session")
def bridge_library() -> Path:
    """The SDT bridge, built against the stub SDK."""
    stub_dir = BUILD_ROOT / "sdt-stub"
    build(STUB_DIR, stub_dir, [])
    stub = built_library(stub_dir, "sdt_stub", ARCHIVE_SUFFIXES)
    bridge_dir = BUILD_ROOT / "native-sdt-gate"
    build(
        NATIVE_DIR,
        bridge_dir,
        [
            "-DPBR_BUILD_SDT_BRIDGE=ON",
            f"-DPBR_SDT_INCLUDE_DIRS={STUB_DIR / 'include'}",
            f"-DPBR_SDT_LIBRARIES={stub}",
        ],
    )
    return built_library(bridge_dir, "pbr_sdt")


@needs_cmake
def test_bridge_exports_every_symbol_python_binds(bridge_library):
    library = ctypes.CDLL(str(bridge_library))
    missing = [name for name in EXPORTS if not hasattr(library, name)]
    assert missing == []


@needs_cmake
def test_renderer_opens_the_bridge_and_renders(bridge_library):
    renderer = PBRPhysicalRenderer(PBRAcousticLibrary(), bridge_library)
    mono, _ = renderer.render_mono_48k(observation("wood"))
    assert mono.shape == (int(0.45 * 48000),)
    assert np.all(np.isfinite(mono))
    assert float(np.max(np.abs(mono))) > 1.0e-3


@needs_cmake
def test_real_library_reproduces_the_golden_canaries(bridge_library):
    """The path the release renders through must reproduce the baseline."""
    renderer = PBRPhysicalRenderer(fixture_library(), bridge_library)
    assert_matches(render_canaries(renderer))
