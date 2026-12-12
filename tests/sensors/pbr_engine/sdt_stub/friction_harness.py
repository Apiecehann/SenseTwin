"""Build and drive the instrumented SDT friction test bridge."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch,
    PbrJobKind,
    make_job,
)

ROOT = Path(__file__).resolve().parents[4]
STUB_DIR = Path(__file__).resolve().parent
NATIVE_DIR = (
    ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine" / "native"
)
BUILD_DIR = ROOT / "build" / "sdt-friction-decay"
SAMPLE_RATE = 48000
RT60 = 0.2
RHO = np.exp(-1.0 / (2.0 * RT60 / np.log(1000.0) * SAMPLE_RATE))
MASS = 1.0
LOADED_NORMAL = 20.0
SEPARATED_NORMAL = 1.0e-7


def cmake_available() -> bool:
    return shutil.which("cmake") is not None


def built_library(build_dir: Path) -> Path:
    suffixes = {".dll", ".so", ".dylib"}
    matches = [
        path for path in build_dir.rglob("pbr_friction_instrumented*")
        if path.suffix in suffixes
    ]
    if not matches:
        raise FileNotFoundError(f"instrumented bridge missing in {build_dir}")
    return sorted(matches)[0]


def build_library(build_dir: Path, source: Path | None = None) -> Path:
    options = []
    if source is not None:
        options.append(f"-DPBR_FRICTION_SOURCE={source}")
    subprocess.run(
        ["cmake", "-S", str(STUB_DIR), "-B", str(build_dir), *options],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--config", "Release"],
        check=True,
    )
    return built_library(build_dir)


class FrictionBridge:
    """Thin generic-batch binding with the instrumented stub trace."""

    def __init__(self, path: Path, *, instrumented: bool = True):
        self.instrumented = instrumented
        self.lib = C.CDLL(str(path))
        self._batch = NativeBatch(self.lib)
        if self.instrumented:
            self._bind_queries()

    def _bind_queries(self) -> None:
        self.lib.SDTStub_ResetTrace.argtypes = []
        self.lib.SDTStub_ResetTrace.restype = None
        self.lib.SDTStub_TraceCount.argtypes = []
        self.lib.SDTStub_TraceCount.restype = C.c_int
        self.lib.SDTStub_TraceAt.argtypes = [
            C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_double),
            C.POINTER(C.c_double),
        ]
        self.lib.SDTStub_TraceAt.restype = C.c_int
        self.lib.SDTStub_LastDspCount.argtypes = [C.c_int]
        self.lib.SDTStub_LastDspCount.restype = C.c_int

    def _invoke(self, normal: np.ndarray, slip: np.ndarray,
                out: np.ndarray) -> None:
        if self.instrumented:
            self.lib.SDTStub_ResetTrace()
        job = make_job(
            PbrJobKind.SDT_LUGRE,
            sample_rate=SAMPLE_RATE,
            frequency_hz=np.array([220.0]),
            rt60_s=np.array([RT60]),
            modal_mass_kg=np.array([MASS]),
            gains=np.array([1.0]),
            n_modes=1,
            k_static=0.55,
            k_dynamic=0.35,
            stribeck_vel=0.003,
            break_away=0.2,
            bristle_stiffness=100.0,
            bristle_dissipation=1.0,
            viscosity=0.0,
            noisiness=0.0,
            seed=12345,
            slip_vel_m_s=slip,
            normal_force_n=normal,
            out_audio=out,
            n_samples=len(normal),
        )
        self._batch.run([job])

    def render(self, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(normal)
        slip = np.full(n, 0.12, dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)
        self._invoke(normal, slip, out)
        trace = self.trace(n) if self.instrumented else np.zeros((n, 3))
        return out, trace

    def trace(self, n: int) -> np.ndarray:
        result = np.zeros((n, 3), dtype=np.float64)
        for index in range(n):
            resonator_id = C.c_int()
            velocity = C.c_double()
            force = C.c_double()
            found = self.lib.SDTStub_TraceAt(
                index, C.byref(resonator_id), C.byref(velocity),
                C.byref(force),
            )
            if not found:
                break
            result[index] = resonator_id.value, velocity.value, force.value
        return result

    def body_dsp_count(self) -> int:
        return int(self.lib.SDTStub_LastDspCount(1))

    def close(self) -> None:
        if os.name == "nt":
            import _ctypes
            _ctypes.FreeLibrary(self.lib._handle)


def contact_schedule() -> np.ndarray:
    segments = (
        np.full(12, LOADED_NORMAL),
        np.full(20, SEPARATED_NORMAL),
        np.full(12, LOADED_NORMAL),
        np.full(20, 0.0),
        np.full(12, LOADED_NORMAL),
    )
    return np.concatenate(segments)


def temp_root() -> Path:
    if os.name == "nt":
        return Path(r"C:\temp") / "SenseTwin" / "sdt-friction-w1"
    return Path.home() / "temp" / "SenseTwin" / "sdt-friction-w1"


def mutation_library(directory: Path,
                     name: str) -> FrictionBridge:
    original = (NATIVE_DIR / "sdt_friction.cpp").read_text(encoding="utf-8")
    call = "    SDTResonator_dsp(body_.get());"
    if original.count(call) != 1:
        raise AssertionError("friction DSP mutation anchor changed")
    replacements = {
        "missing-separation-dsp": (
            "    if (normal > kSeparationFloor) "
            "SDTResonator_dsp(body_.get());"
        ),
        "double-dsp": call + "\n" + call,
    }
    mutated = original.replace(call, replacements[name])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.cpp"
    path.write_text(mutated, encoding="utf-8")
    return FrictionBridge(build_library(directory / "build", path))


def make_temp_directory() -> tempfile.TemporaryDirectory:
    temp_root().mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=temp_root())
