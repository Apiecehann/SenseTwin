"""Compile and call the pinned authoritative SDT C oracle (tests only)."""
from __future__ import annotations

import _ctypes
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

SDT_COMMIT = "0509de418e7bebc8b37866b3b4458e0acc8cf1f4"
SDT_HASHES = {
    "SDTInteractors.c":
        "e6c49d1f0bc6621930fc1ad595976725509b653a6d62a2aed11911b632cadedc",
    "SDTResonators.c":
        "24dee3e74c7851dc2c56b3c441f7b7262af6a0532195b168507b6c21183d315d",
    "SDTCommon.c":
        "cb315e031e74db8b492f13262952fb4f7dc9f60380ea2dc1f12b984201c0c732",
    "SDTCommon.h":
        "63e9dbda02c0fe4bd8139dd4712e73459e63ae3405a2637ad27c9526350d792e",
    "SDTStructs.c":
        "95c3467ef6885e258b8e0bceeb5c163e3b25f8a9d5f0bfec4c829534aae00b91",
    "SDTOscillators.c":
        "704be12f1900ad9486d2bf31a5dea944bfa4ccc80dfa105c09cb8793770f6ce6",
}
_DOUBLE = ctypes.POINTER(ctypes.c_double)


def _run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, text=True,
                          timeout=540, **kwargs)


def _verify_hashes(root):
    for name, expected in SDT_HASHES.items():
        actual = hashlib.sha256((root / "src" / "SDT" / name).read_bytes())
        if actual.hexdigest() != expected:
            pytest.fail(f"authoritative SDT source hash mismatch: {name}")


def _source_root():
    root = Path(os.environ.get("SENSETWIN_SDT_SOURCE",
                               r"C:\temp\SenseTwin\sdt-source"))
    if not root.is_dir():
        pytest.skip(
            "set SENSETWIN_SDT_SOURCE to the pinned SDT source checkout")
    command = ["git", "-C", str(root), "rev-parse", "HEAD"]
    commit = _run(command).stdout.strip()
    if commit != SDT_COMMIT:
        pytest.fail(f"SDT source must be {SDT_COMMIT}, found {commit}")
    _verify_hashes(root)
    return root


def _compiler():
    found = shutil.which("clang-cl")
    if found:
        return found
    default = r"C:\Program Files (x86)"
    roots = Path(os.environ.get("ProgramFiles(x86)", default))
    pattern = "Microsoft Visual Studio/*/BuildTools/VC/Tools/Llvm/x64/bin/"
    candidates = sorted(roots.glob(f"{pattern}clang-cl.exe"))
    if not candidates:
        pytest.skip(
            "test oracle requires clang-cl from Visual Studio Build Tools")
    return str(candidates[-1])


def _compile(root, build):
    (build / "json-builder.h").write_text(
        "/* Pinned SDT JSON submodule is absent; oracle stubs JSON. */\n",
        encoding="utf-8")
    library = build / "lugre_oracle.dll"
    command = [
        _compiler(), "/nologo", "/TC", "/LD", "/O2",
        "/D_CRT_SECURE_NO_WARNINGS",
        "/DSDT_ERROR", f"/I{build}", f"/I{root / 'src' / 'SDT'}",
        str(Path(__file__).with_name("lugre_oracle.c")), f"/Fe{library}",
        f"/Fd{build / 'oracle.pdb'}", "/link", "/MACHINE:X64",
    ]
    result = _run(command, cwd=build)
    if result.stderr:
        print(result.stderr)
    return library


class SdtOracle:
    """ctypes boundary around the test-only DLL; never used in production."""

    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.render = self.library.lugre_oracle_render
        self.render.argtypes = [
            _DOUBLE, _DOUBLE, _DOUBLE, ctypes.c_int, ctypes.c_int,
            _DOUBLE, ctypes.c_double, _DOUBLE, _DOUBLE, ctypes.c_int,
            _DOUBLE, _DOUBLE, _DOUBLE,
        ]
        self.render.restype = ctypes.c_int

    def close(self):
        _ctypes.FreeLibrary(self.library._handle)

    def __call__(self, slip, normal, modes, params, sample_rate,
                 initial_state=None, initial_scalars=None, *, work=False):
        arrays = [np.ascontiguousarray(value, dtype=np.float64) for value in
                  (slip, normal, modes, params)]
        state = np.zeros((len(modes) + 1, 4), dtype=np.float64)
        scalars = np.zeros(6, dtype=np.float64)
        has_initial = initial_state is not None
        if has_initial:
            state[:] = initial_state
            scalars[:5] = initial_scalars
        audio = np.empty(len(slip), dtype=np.float64)
        pointers = [value.ctypes.data_as(_DOUBLE) for value in arrays]
        initial_pointers = [value.ctypes.data_as(_DOUBLE)
                            for value in (state, scalars)]
        outputs = [value.ctypes.data_as(_DOUBLE)
                   for value in (audio, state, scalars)]
        status = self.render(
            *pointers[:3], len(modes), len(slip), pointers[3], sample_rate,
            *initial_pointers, int(has_initial), *outputs)
        if status != 0:
            raise RuntimeError(f"SDT oracle failed with status {status}")
        return _results(audio, state, scalars, work)


def _results(audio, state, scalars, work):
    if work:
        return audio, state, scalars[:5], scalars[5]
    return audio, state, scalars[:5]


def _temp_root():
    root = Path(os.environ.get("SENSETWIN_TEST_TEMP", r"C:\temp\SenseTwin"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_oracle():
    """Build in a unique task-local directory."""
    root = _source_root()
    build = Path(tempfile.mkdtemp(prefix="lugre-warp-oracle-",
                                  dir=_temp_root()))
    return SdtOracle(_compile(root, build)), build
