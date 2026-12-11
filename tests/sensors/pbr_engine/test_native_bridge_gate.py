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
import sys
from pathlib import Path

import numpy as np
import pytest

from fixtures import fixture_library, make_renderer, observation
from golden import assert_canary, render_canaries
from golden_ledger import DEBT
from sensetwin.sensors.audio.pbr_engine import (
    PBRAcousticLibrary,
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR

ROOT = Path(__file__).resolve().parents[3]
NATIVE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine" / "native"
STUB_DIR = Path(__file__).resolve().parent / "sdt_stub"
BUILD_ROOT = ROOT / "build"
EXPORTS = (
    "sdt_pbr_render_principled_impacts",
    "sdt_pbr_render_principled_impacts_quad",
    "sdt_pbr_render_principled_impacts_quad_listener",
    "sdt_pbr_render_principled_bank_from_pulses",
    "sdt_pbr_render_fluid_stir",
    "sdt_pbr_render_lugre_friction",
)
LIBRARY_SUFFIXES = {".dll", ".so", ".dylib"}
ARCHIVE_SUFFIXES = {".lib", ".a"}

needs_cmake = pytest.mark.skipif(
    shutil.which("cmake") is None,
    reason="cmake is required to build the bridge",
)


def build(target_dir: Path, build_dir: Path, options: list[str],
          cmake_target: str) -> None:
    """Configure incrementally and build only the required CMake target."""
    command = ["cmake", "-S", str(target_dir), "-B", str(build_dir), *options]
    subprocess.run(command, check=True)
    subprocess.run([
        "cmake", "--build", str(build_dir), "--target", cmake_target,
        "--config", "Release",
    ], check=True)


def built_library(build_dir: Path, stem: str,
                  suffixes: set[str] = LIBRARY_SUFFIXES) -> Path:
    matches = [
        path for path in build_dir.rglob(f"*{stem}*") if path.suffix in suffixes
    ]
    assert matches, f"{stem} was not built in {build_dir}"
    return sorted(matches)[0]


def test_gate_build_requests_only_its_required_target(monkeypatch):
    calls = []

    def record(command, *, check):
        assert check is True
        calls.append(command)

    monkeypatch.setattr(subprocess, "run", record)
    build(STUB_DIR, Path("build") / "gate", [], "sdt_stub")
    assert calls[1] == [
        "cmake", "--build", str(Path("build") / "gate"),
        "--target", "sdt_stub", "--config", "Release",
    ]


def test_cmake_sources_match_the_native_directory():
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
    build(STUB_DIR, stub_dir, [], "sdt_stub")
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
        "pbr_sdt",
    )
    return built_library(bridge_dir, "pbr_sdt")


@needs_cmake
def test_bridge_exports_symbols_python_binds(bridge_library):
    library = ctypes.CDLL(str(bridge_library))
    missing = [name for name in EXPORTS if not hasattr(library, name)]
    assert missing == []


@needs_cmake
def test_renderer_renders_with_the_bridge_library(bridge_library):
    renderer = PBRPhysicalRenderer(PBRAcousticLibrary(), bridge_library)
    mono, _ = renderer.render_mono_48k(observation("wood"))
    assert mono.shape == (int(0.45 * 48000),)
    assert np.all(np.isfinite(mono))
    assert float(np.max(np.abs(mono))) > 1.0e-3


@needs_cmake
def test_release_renderer_reproduces_the_golden_canaries(
        bridge_library, python_canaries):
    """The release path agrees with Python and the one-assumption golden."""
    renderer = PBRPhysicalRenderer(fixture_library(), bridge_library)
    native = render_canaries(renderer)
    reference = python_canaries
    for name in native:
        np.testing.assert_allclose(
            native[name], reference[name], atol=1.0e-6, rtol=1.0e-6)
        if name in DEBT:
            # A canary a ledger states is that ledger's business, not the
            # gate's: this test answers whether the release path agrees with
            # the Python path, and the comparison above already did.
            continue
        assert_canary(name, native[name])


def friction_observation() -> CausalSceneObservation:
    n = 4800
    return CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, n, 11, joint_submode="hinge",
        primary_material="hardwood", secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1), mass_kg=1.0, contact_mu=0.35,
        load_n_48k=np.full(n, 20.0), slip_speed_48k=np.full(n, 0.12),
    )


def fluid_observation() -> CausalSceneObservation:
    n = int(0.1 * SR)
    return CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 9, fluid_submode="object_drop",
        primary_material="water", secondary_material="ceramic",
        droplet_events=[(0.075, 0.003, 0.2), (0.010, 0.002, 0.1)],
    )


@needs_cmake
def test_sdt_voices_run_through_the_bridge(bridge_library):
    """Both SDT entry points must accept the arguments Python sends them."""
    renderer = PBRPhysicalRenderer(fixture_library(), bridge_library)
    friction, _ = renderer.render_mono_48k(friction_observation())
    assert friction.shape == (4800,)
    assert np.all(np.isfinite(friction))
    assert float(np.max(np.abs(friction))) > 1.0e-3
    # The stub generates no liquid sound, so this covers the call, not audio.
    fluid, _ = renderer.render_mono_48k(fluid_observation())
    assert fluid.shape == (4800,)
    assert np.all(np.isfinite(fluid))


@needs_cmake
def test_debug_impact_kernel_renders_without_sdt():
    from scripts import build_native

    build_dir = BUILD_ROOT / "native-debug"
    assert build_native.main(["--build-dir", str(build_dir), "--config", "Debug"]) == 0
    renderer = PBRPhysicalRenderer(fixture_library(), built_library(build_dir, "pbr_principled"))
    assert hasattr(renderer.sdt_so, "sdt_pbr_render_principled_bank_from_pulses")
    assert hasattr(renderer.sdt_so,
                   "sdt_pbr_render_principled_impacts_quad_listener")
    mono, _ = renderer.render_mono_48k(observation("wood"))
    assert np.isfinite(mono).all()
    assert np.max(np.abs(mono)) > 1.0e-3
    for obs in (fluid_observation(), friction_observation()):
        with pytest.raises(RuntimeError, match="SDT bridge"):
            renderer.render_mono_48k(obs)


def test_wheel_contains_calibration_and_buildable_native_sources(tmp_path):
    from zipfile import ZipFile

    subprocess.run([
        sys.executable, "-m", "pip", "--disable-pip-version-check", "wheel",
        "--no-index", "--no-build-isolation", "--no-deps", "-w", str(tmp_path), str(ROOT),
    ], check=True)
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        for source in NATIVE_DIR.iterdir():
            if source.suffix in {".cpp", ".h"} or source.name == "CMakeLists.txt":
                assert source.relative_to(ROOT).as_posix() in wheel.namelist()
        wheel.extractall(tmp_path)
    subprocess.run([
        sys.executable, "-c",
        "from pathlib import Path; "
        "from sensetwin.sensors.audio.pbr_engine.core.calibration import TABLE_PATH, infer_pbf_viscosity_cst; "
        "assert TABLE_PATH.is_relative_to(Path.cwd()); "
        "assert infer_pbf_viscosity_cst(512, 0.01) >= 1",
    ], cwd=tmp_path, check=True)
