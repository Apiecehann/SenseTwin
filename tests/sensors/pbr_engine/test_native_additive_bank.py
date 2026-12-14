"""Mathematical-equivalence and validation coverage for additive pulse banks.

K=8 grouped additive summation can change floating-point roundoff relative to
legacy unpartitioned rendering. Partitioned audio therefore uses a tolerance,
not bitwise equality. D2 measured max absolute difference 8.68e-19 and max
relative difference 2.18e-14, far inside the approved tolerance below.
"""
from __future__ import annotations

import numpy as np
import pytest

from job_adapter import run_job
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
from test_native_listener import _invoke_listener
from test_native_parity import SR, _buffers, _case, _invoke, native_lib

def _count(values):
    return 0 if values is None else len(values)


def _invoke_additive(library, modes, quad, real, imag, listener_stride,
                     pickup, events, seating, audio, pulses):
    stride = pulses.shape[1] if pulses is not None else 512
    return run_job(
        library, abi.PbrJobKind.PULSE_BANK, sample_rate=SR,
        modes=modes, n_modes=_count(modes), quad=quad,
        listener_real=real, listener_imag=imag,
        listener_stride=listener_stride, pickup=pickup, events=events,
        n_events=_count(events), seating_decay=seating, pulses=pulses,
        pulse_stride=stride, out_audio=audio, n_samples=len(audio))


def _partition_case(listener_stride=0):
    case = _case()
    modes = np.vstack((case["modes_a"], case["modes_a"][:1],
                       case["modes_a"][:1], case["modes_a"][:1],
                       case["modes_a"][:1], case["modes_b"]))
    modes[:, 0] = np.linspace(700.0, 3100.0, len(modes))
    pickup = np.concatenate((case["pickup_a"], case["pickup_a"][:, :1],
                             case["pickup_a"][:, :1], case["pickup_a"][:, :1],
                             case["pickup_a"][:, :1], case["pickup_b"]),
                            axis=1)
    quad = np.linspace(0.01, -0.004, len(modes))
    if listener_stride:
        real = np.linspace(1.1, 0.4, len(modes) * listener_stride)
        imag = np.linspace(0.02, -0.01, len(modes) * listener_stride)
    else:
        real = np.linspace(1.1, 0.4, len(modes))
        imag = np.linspace(0.02, -0.01, len(modes))
    return modes, quad, pickup, real, imag


def _slice_bank(values, first, last, stride):
    if stride == 0:
        return values[first:last]
    return values[first * stride:last * stride]


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("listener_stride", [0, 2048], ids=["fixed", "tracks"])
def test_additive_banks_match_legacy_mathematically(native_lib, groups,
                                                   listener_stride):
    n = 2048
    modes, quad, pickup, real, imag = _partition_case(listener_stride)
    events = _case()["event"]
    empty = np.empty((0, 4))
    no_pickup = np.empty((1, 0))
    case = dict(_case(), modes_a=modes[:4], modes_b=modes[4:],
                pickup_a=pickup[:, :4], pickup_b=pickup[:, 4:],
                quad_a=quad[:4], quad_b=quad[4:],
                real_a=_slice_bank(real, 0, 4, listener_stride),
                imag_a=_slice_bank(imag, 0, 4, listener_stride),
                real_b=_slice_bank(real, 4, len(modes), listener_stride),
                imag_b=_slice_bank(imag, 4, len(modes), listener_stride),
                listener_stride=listener_stride)
    legacy = _buffers()
    assert _invoke_listener(native_lib, case, legacy) == 0
    prep = _buffers()
    empty_case = dict(_case(), modes_a=empty, modes_b=empty,
                      pickup_a=no_pickup, pickup_b=no_pickup,
                      quad_a=np.empty(0), quad_b=np.empty(0))
    assert _invoke(native_lib, empty_case, prep) == 0
    for key in ("force", "df", "pulses", "derivatives"):
        np.testing.assert_array_equal(prep[key], legacy[key])
    pulses_before = prep["pulses"].copy()
    audio = np.zeros(n)
    edges = np.linspace(0, len(modes), groups + 1, dtype=int)
    for first, last in zip(edges[:-1], edges[1:]):
        rc = _invoke_additive(
            native_lib, modes[first:last], quad[first:last],
            _slice_bank(real, first, last, listener_stride),
            _slice_bank(imag, first, last, listener_stride), listener_stride,
            pickup[:, first:last], events, np.ones(n), audio, prep["pulses"])
        assert rc == 0
    peak = max(float(np.max(np.abs(legacy["audio"]))), 1.0e-12)
    np.testing.assert_allclose(audio, legacy["audio"],
                               rtol=1e-9, atol=peak * 1e-12)
    np.testing.assert_array_equal(prep["pulses"], pulses_before)


def test_additive_export_accumulates_without_clearing(native_lib):
    modes, quad, pickup, real, imag = _partition_case()
    events = _case()["event"]
    pulses = np.ones((1, 512))
    audio = np.full(2048, 0.25)
    kwargs = (modes, quad, real, imag, 0, pickup, events, np.ones(2048),
              audio, pulses)
    assert _invoke_additive(native_lib, *kwargs) == 0
    once = audio.copy()
    assert np.any(once != 0.25)
    assert _invoke_additive(native_lib, *kwargs) == 0
    np.testing.assert_allclose(audio, once + (once - 0.25), rtol=0, atol=1e-15)


def test_additive_empty_bank_leaves_audio_unchanged(native_lib):
    events = _case()["event"]
    pulses = np.ones((1, 512))
    audio = np.full(2048, 0.25)
    rc = _invoke_additive(
        native_lib, np.empty((0, 4)), np.empty(0),
        np.empty(0), np.empty(0), 0, np.empty((1, 0)), events,
        np.ones(2048), audio, pulses)
    assert rc == 0
    np.testing.assert_array_equal(audio, np.full(2048, 0.25))


def test_additive_empty_event_plan_leaves_audio_unchanged(native_lib):
    audio = np.full(2048, 0.25)
    rc = _invoke_additive(
        native_lib, None, None, None, None, 0, None, None, None, audio, None)
    assert rc == 0
    np.testing.assert_array_equal(audio, np.full(2048, 0.25))


def test_additive_rejects_event_outside_clip_without_writes(native_lib):
    modes, quad, pickup, real, imag = _partition_case()
    events = _case()["event"].copy()
    events[0, 0] = 1.0
    pulses = np.ones((1, 512))
    audio = np.full(2048, 0.25)
    rc = _invoke_additive(
        native_lib, modes, quad, real, imag, 0, pickup,
        events, np.ones(2048), audio, pulses)
    assert rc == -2
    np.testing.assert_array_equal(audio, np.full(2048, 0.25))


@pytest.mark.parametrize("stride", [-1, 1, 2047, 2049])
def test_additive_rejects_bad_listener_stride_without_writes(native_lib,
                                                             stride):
    modes, quad, pickup, real, imag = _partition_case()
    pulses = np.ones((1, 512))
    audio = np.full(2048, 0.25)
    rc = _invoke_additive(
        native_lib, modes, quad, real, imag, stride, pickup,
        _case()["event"], np.ones(2048), audio, pulses)
    assert rc == -1
    np.testing.assert_array_equal(audio, np.full(2048, 0.25))


def test_additive_rejects_nonfinite_pulses_without_writes(native_lib):
    modes, quad, pickup, real, imag = _partition_case()
    pulses = np.ones((1, 512))
    pulses[0, 7] = np.nan
    audio = np.full(2048, 0.25)
    rc = _invoke_additive(
        native_lib, modes, quad, real, imag, 0, pickup,
        _case()["event"], np.ones(2048), audio, pulses)
    assert rc == -1
    np.testing.assert_array_equal(audio, np.full(2048, 0.25))


def test_additive_matches_independent_reference(native_lib):
    modes, quad, pickup, real, imag = _partition_case(2048)
    events = _case()["event"]
    pulses = np.ones((1, 512))
    native, reference = np.zeros(2048), np.zeros(2048)
    assert _invoke_additive(
        native_lib, modes, quad, real, imag,
        2048, pickup, events, np.ones(2048), native, pulses) == 0
    assert run_job(
        ReferenceSymbol(), abi.PbrJobKind.PULSE_BANK, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=quad, listener_real=real,
        listener_imag=imag, listener_stride=2048, pickup=pickup, events=events,
        n_events=len(events), seating_decay=np.ones(2048), pulses=pulses,
        pulse_stride=pulses.shape[1], out_audio=reference, n_samples=2048,
    ) == 0
    np.testing.assert_allclose(native, reference, rtol=1e-9, atol=1e-12)


def test_two_additive_jobs_accumulate_in_one_batch(native_lib):
    modes, quad, pickup, real, imag = _partition_case()
    events = _case()["event"]
    pulses = np.ones((1, 512))
    audio = np.full(2048, 0.25)
    jobs = [abi.make_job(
        abi.PbrJobKind.PULSE_BANK, sample_rate=SR, modes=modes,
        n_modes=len(modes), quad=quad, listener_real=real, listener_imag=imag,
        listener_stride=0, pickup=pickup, events=events, n_events=len(events),
        seating_decay=np.ones(2048), pulses=pulses, pulse_stride=512,
        out_audio=audio, n_samples=2048) for _ in range(2)]
    single = np.full(2048, 0.25)
    assert _invoke_additive(
        native_lib, modes, quad, real, imag, 0, pickup, events,
        np.ones(2048), single, pulses) == 0
    delta = single - 0.25
    np.testing.assert_array_equal(
        abi.NativeBatch(native_lib).run(jobs), np.zeros(2, np.int32))
    np.testing.assert_allclose(audio, 0.25 + 2.0 * delta, rtol=0, atol=1e-15)
    assert _invoke_additive(
        native_lib, modes, quad, real, imag, 0, pickup, events,
        np.ones(2048), audio, pulses) == 0
    np.testing.assert_allclose(audio, 0.25 + 3.0 * delta, rtol=0, atol=1e-15)


def test_additive_export_parameter_order():
    assert [name for name, _ in abi.PbrPulseBankJob._fields_] == [
        "modes", "n_modes", "quad", "listener_real", "listener_imag",
        "listener_stride", "pickup", "events", "n_events", "seating_decay",
        "pulses", "pulse_stride", "out_audio", "n_samples",
    ]
