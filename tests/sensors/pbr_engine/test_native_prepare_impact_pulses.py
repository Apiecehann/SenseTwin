"""Focused parity and validation tests for pulse-only impact preparation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from job_adapter import run_job
from sensetwin.sensors.audio.pbr_engine.render.rigid.mixin import (
    _residual_drive,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind
from test_friction_render import _renderer
from test_native_parity import SR, native_lib


def _invoke_pulses(fn, events, pulses, derivatives, n_samples=4096,
                   stride=512, rate=SR, n_events=None):
    if n_events is None:
        n_events = 0 if events is None else len(events)
    return run_job(
        fn, PbrJobKind.PREPARE_IMPACT_PULSES, sample_rate=rate,
        events=events, n_events=n_events, out_pulses=pulses,
        out_derivatives=derivatives, pulse_stride=stride, n_samples=n_samples)


def _invoke_empty_impacts(fn, events, n_samples=4096, stride=512):
    count = len(events)
    audio = np.full(n_samples, 0.25)
    force = np.full(n_samples, 0.5)
    slope = np.full(n_samples, 0.75)
    pulses = np.full((count, stride), 0.125)
    derivatives = np.full((count, stride), 0.25)
    empty = np.empty((0, 4))
    code = run_job(
        fn, PbrJobKind.IMPACT, sample_rate=SR,
        modes_a=empty, n_modes_a=0, pickup_a=None,
        modes_b=empty, n_modes_b=0, pickup_b=None,
        events=events, n_events=count, seating_decay=np.ones(n_samples),
        out_audio=audio, out_force=force, out_dforce_dt=slope,
        out_event_force=pulses, out_event_dforce_dt=derivatives,
        pulse_stride=stride, n_samples=n_samples)
    return code, pulses, derivatives


def _events():
    return np.array([
        [0.0, 0.5, 0.1, 1.0e6, 0.0, 1.0e-4],
        [0.01013, 0.8, 0.2, 2.0e6, 0.1, 2.0e-4],
        [0.05007, 0.3, 0.05, 5.0e5, 0.0, 5.0e-5],
        [0.02003, 1.2, 0.4, 4.0e6, 0.2, 3.0e-4],
        [0.08499, 0.6, 0.15, 1.5e6, 0.05, 1.5e-4],
    ])


@pytest.mark.parametrize("count", [1, 5], ids=["single", "multiple"])
def test_pulse_only_matches_empty_bank_impacts_exactly(native_lib, count):
    events = _events()[:count]
    expected = _invoke_empty_impacts(native_lib, events)
    pulses = np.full((count, 512), np.nan)
    derivatives = np.full((count, 512), np.nan)
    code = _invoke_pulses(native_lib, events,
                          pulses, derivatives)
    assert code == expected[0] == 0
    np.testing.assert_array_equal(pulses, expected[1])
    np.testing.assert_array_equal(derivatives, expected[2])


def _measured_contact(duration=0.0018333333333333333):
    return SimpleNamespace(
        time_s=0.0, velocity_m_s=0.3673215769178579,
        mass_eff_kg=0.05554124664824583,
        law=SimpleNamespace(k_hertz=230107157.1514236,
                            diss_hc=0.0973550094226247,
                            tau_c_s=0.0005596574662527818),
        measured_load=(0.020401498302817345, duration,
                       13.88516616821289))


def test_measured_pulse_preserves_force_evidence(native_lib):
    contact = _measured_contact()
    plan = SimpleNamespace(contacts=(contact,))
    pulses = np.zeros((1, 512))
    derivatives = np.zeros_like(pulses)
    renderer = _renderer(native_lib)
    rows, prepared, slopes = renderer._prepare_principled_pulses(
        plan, 4096, None)
    pulse = prepared[0]
    native = _invoke_empty_impacts(native_lib, rows)[1][0]
    impulse, duration, peak = contact.measured_load
    assert native.max() > 5.0 * peak
    assert native.sum() / SR > 1.5 * impulse
    assert rows.shape == (1, 6)
    assert pulse.sum() / SR == pytest.approx(impulse, rel=1.0e-14)
    assert pulse.max() == pytest.approx(peak, rel=1.0e-12)
    assert impulse ** 2 / (2.0 * contact.mass_eff_kg) == pytest.approx(
        0.0037469552640389345, rel=1.0e-14)
    active = np.flatnonzero(pulse)
    assert active[0] == 0
    assert len(active) == int(np.ceil(duration * SR))
    assert np.all(np.isfinite(slopes))
    bank = SimpleNamespace(frequency_hz=np.ones(1))
    residual, _remaining = _residual_drive(bank, contact, pulse)
    assert residual is None


def test_measured_pulse_stride_covers_longer_evidence(native_lib):
    contact = _measured_contact(0.01)
    renderer = _renderer(native_lib)
    assert renderer._contact_pulse_stride(contact) >= 0.01 * SR + 128
    plan = SimpleNamespace(contacts=(contact,))
    _rows, pulses, _derivatives = renderer._prepare_principled_pulses(
        plan, 4096, None)
    active = np.flatnonzero(pulses[0])
    assert len(active) == int(np.ceil(0.01 * SR))


def test_zero_events_allow_null_inputs_and_outputs(native_lib):
    fn = native_lib
    assert _invoke_pulses(fn, None, None, None, stride=0) == 0
    pulses = np.empty((0, 512))
    derivatives = np.empty((0, 512))
    assert _invoke_pulses(fn, pulses, pulses, derivatives) == 0


@pytest.mark.parametrize("field,value,code", [
    ("events", None, -1),
    ("pulses", None, -1),
    ("derivatives", None, -1),
    ("n_events", -1, -1),
    ("n_samples", 0, -1),
    ("stride", 0, -1),
    ("stride", 96, -1),
    ("rate", 0.0, -1),
    ("rate", np.nan, -1),
    ("rate", 1.0e7 + 1.0, -1),
], ids=["null-events", "null-pulses", "null-derivatives", "negative-count",
        "zero-samples", "zero-stride", "short-stride", "zero-rate",
        "nan-rate", "excessive-rate"])
def test_invalid_arguments_are_transactional(native_lib, field, value, code):
    events = _events()[:1].copy()
    pulses = np.full((1, 512), 0.25)
    derivatives = np.full((1, 512), 0.5)
    options = {"events": events, "pulses": pulses,
               "derivatives": derivatives, "n_events": 1, field: value}
    result = _invoke_pulses(native_lib, **options)
    assert result == code
    np.testing.assert_array_equal(pulses, 0.25)
    np.testing.assert_array_equal(derivatives, 0.5)


@pytest.mark.parametrize("column,value,code", [
    (0, -0.1, -2),
    (0, 4096.0 / SR, -2),
    (0, np.nan, -2),
    (0, np.inf, -2),
    (1, 0.0, -3),
    (2, 0.0, -3),
    (3, 0.0, -3),
    (4, -0.1, -3),
    (5, 0.0, -3),
    (1, 1.0e308, -3),
], ids=["negative-time", "past-final", "nan-time", "infinite-time",
        "zero-velocity", "zero-mass", "zero-stiffness", "negative-loss",
        "zero-duration", "overflow"])
def test_invalid_later_event_leaves_all_outputs_untouched(
        native_lib, column, value, code):
    events = _events()
    events[-1, column] = value
    pulses = np.full((len(events), 512), 0.25)
    derivatives = np.full((len(events), 512), 0.5)
    result = _invoke_pulses(native_lib, events,
                            pulses, derivatives)
    assert result == code
    np.testing.assert_array_equal(pulses, 0.25)
    np.testing.assert_array_equal(derivatives, 0.5)
