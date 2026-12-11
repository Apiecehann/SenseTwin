"""Parity between the native principled kernel and the Python reference.

The kernel is the single production solver, so this test pins its behaviour
against ``reference_kernel``: an independent scipy decimation and damped pole
implementation of the same C ABI.

The native library is optional in a source checkout. Build the SDT-free
kernel with ``python scripts/build_native.py``; set ``PBR_NATIVE_LIB`` to test
a specific build. The bridge gate also builds a library that contains the
kernel, so a full engine run verifies the kernel even when only that gate has
built. Without either library these tests skip.
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import os

import numpy as np
import pytest

from reference_kernel import ReferenceSymbol

ROOT = Path(__file__).resolve().parents[3]
SR = 48000
CANDIDATES = (
    Path(os.environ["PBR_NATIVE_LIB"]) if os.environ.get("PBR_NATIVE_LIB")
    else None,
    ROOT / "build" / "native" / "Release" / "pbr_principled.dll",
    ROOT / "build" / "native" / "pbr_principled.dll",
    ROOT / "build" / "native" / "Release" / "libpbr_principled.so",
    ROOT / "build" / "native" / "libpbr_principled.so",
    ROOT / "build" / "native-sdt-gate" / "Release" / "pbr_sdt.dll",
    ROOT / "build" / "native-sdt-gate" / "pbr_sdt.dll",
    ROOT / "build" / "native-sdt-gate" / "libpbr_sdt.so",
    ROOT / "build" / "native-sdt-gate" / "Release" / "libpbr_sdt.dylib",
)
QUAD_SYMBOL = "sdt_pbr_render_principled_impacts_quad"


def _library():
    for candidate in CANDIDATES:
        if candidate is not None and candidate.is_file():
            return C.CDLL(str(candidate))
    return None


@pytest.fixture(scope="session")
def native_lib():
    lib = _library()
    if lib is None:
        pytest.skip("native principled kernel not built")
    return lib


def _bind(lib):
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dptr = C.POINTER(C.c_double)
    fn = getattr(lib, QUAD_SYMBOL)
    fn.argtypes = [arr, C.c_int, dptr, arr, arr, C.c_int, dptr, arr, arr,
                   C.c_int, arr, C.c_double, arr, arr, arr, arr, arr,
                   C.c_int, C.c_int]
    fn.restype = C.c_int
    return fn


def _case():
    """One strike against a two-mode body: the smallest useful plan."""
    event = np.array([[0.010, 0.50, 0.10, 1.0e6, 0.0, 1.0e-4]], dtype=np.float64)
    modes_a = np.array([[1000.0, 0.20, 1.0, 1.0],
                        [2500.0, 0.12, 1.0, 0.5]], dtype=np.float64)
    modes_b = np.array([[1500.0, 0.30, 0.8, 0.7]], dtype=np.float64)
    quad_a = np.array([0.010, 0.002], dtype=np.float64)
    quad_b = np.array([0.004], dtype=np.float64)
    pickup_a = np.array([[1.0, 0.6]], dtype=np.float64)
    pickup_b = np.array([[0.8]], dtype=np.float64)
    return dict(event=event, modes_a=modes_a, modes_b=modes_b, quad_a=quad_a,
                quad_b=quad_b, pickup_a=pickup_a, pickup_b=pickup_b)


def _buffers(n=2048, stride=512):
    return dict(
        audio=np.zeros(n), force=np.zeros(n), df=np.zeros(n),
        pulses=np.zeros((1, stride)), derivatives=np.zeros((1, stride)),
    )


def _invoke(symbol, case, buffers, *, quads=True):
    n = len(buffers["audio"])
    stride = buffers["pulses"].shape[1]
    seating = np.ones(n, dtype=np.float64)
    qa = case["quad_a"].ctypes.data_as(C.POINTER(C.c_double))
    qb = case["quad_b"].ctypes.data_as(C.POINTER(C.c_double))
    if not quads:
        qa = C.POINTER(C.c_double)()
        qb = C.POINTER(C.c_double)()
    code = symbol(
        np.ascontiguousarray(case["modes_a"]), len(case["modes_a"]), qa,
        np.ascontiguousarray(case["pickup_a"]),
        np.ascontiguousarray(case["modes_b"]), len(case["modes_b"]), qb,
        np.ascontiguousarray(case["pickup_b"]),
        np.ascontiguousarray(case["event"]), len(case["event"]), seating, SR,
        buffers["audio"], buffers["force"], buffers["df"],
        buffers["pulses"], buffers["derivatives"], stride, n,
    )
    return code


def test_native_principled_kernel_matches_reference(native_lib):
    case = _case()
    native = _buffers()
    reference = _buffers()
    assert _invoke(_bind(native_lib), case, native) == 0
    assert _invoke(ReferenceSymbol().sdt_pbr_render_principled_impacts_quad,
                   case, reference) == 0
    peak = max(float(np.max(np.abs(reference["audio"]))), 1.0e-30)
    np.testing.assert_allclose(native["audio"], reference["audio"],
                               rtol=1e-9, atol=peak * 1e-9)
    for key in ("force", "df"):
        scale = max(float(np.max(np.abs(reference[key]))), 1.0e-30)
        np.testing.assert_allclose(native[key], reference[key],
                                   rtol=1e-9, atol=scale * 1e-9)
    np.testing.assert_allclose(native["pulses"], reference["pulses"],
                               rtol=1e-9, atol=1e-12)


def test_native_principled_kernel_is_deterministic(native_lib):
    case = _case()
    first, second = _buffers(), _buffers()
    fn = _bind(native_lib)
    assert _invoke(fn, case, first) == 0
    assert _invoke(fn, case, second) == 0
    for key in ("audio", "force", "df", "pulses", "derivatives"):
        np.testing.assert_array_equal(first[key], second[key])


def _bind_nullable_quad(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, QUAD_SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_int, ptr, ptr,
                   ptr, C.c_int, ptr, C.c_double, ptr, ptr, ptr, ptr,
                   ptr, C.c_int, C.c_int]
    fn.restype = C.c_int
    return fn


def _ptr(values):
    return values.ctypes.data_as(C.POINTER(C.c_double))


def _assert_unchanged_except(buffers, missing):
    for key, values in buffers.items():
        if key == missing:
            continue
        np.testing.assert_array_equal(values, np.full_like(values, 7.0))


@pytest.mark.parametrize("missing", ["force", "df"])
def test_legacy_quad_rejects_null_force_outputs_without_writes(native_lib,
                                                               missing):
    case = _case()
    buffers = _buffers()
    for values in buffers.values():
        values.fill(7.0)
    null = C.POINTER(C.c_double)()
    force = null if missing == "force" else _ptr(buffers["force"])
    df = null if missing == "df" else _ptr(buffers["df"])
    n = len(buffers["audio"])
    seating = np.ones(n)
    rc = _bind_nullable_quad(native_lib)(
        _ptr(case["modes_a"]), len(case["modes_a"]), _ptr(case["quad_a"]),
        _ptr(case["pickup_a"]), _ptr(case["modes_b"]),
        len(case["modes_b"]), _ptr(case["quad_b"]), _ptr(case["pickup_b"]),
        _ptr(case["event"]), len(case["event"]), _ptr(seating), SR,
        _ptr(buffers["audio"]), force, df, _ptr(buffers["pulses"]),
        _ptr(buffers["derivatives"]), buffers["pulses"].shape[1], n)
    assert rc == -1
    _assert_unchanged_except(buffers, missing)


def test_native_principled_kernel_rejects_bad_input(native_lib):
    case = _case()
    fn = _bind(native_lib)
    buffers = _buffers()
    bad_event = dict(case, event=np.array([[-1.0, 0.5, 0.1, 1e6, 0.0, 1e-4]]))
    assert _invoke(fn, bad_event, buffers) == -2
    bad_velocity = dict(case, event=np.array([[0.01, 0.0, 0.1, 1e6, 0.0, 1e-4]]))
    assert _invoke(fn, bad_velocity, _buffers()) == -3
