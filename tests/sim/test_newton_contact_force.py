"""The Newton meter preserves per-contact substep impulses."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_force import ContactForceMeter


def _array(values, dtype):
    return wp.array(np.asarray(values), dtype=dtype, device="cpu")


def _meter():
    meter = object.__new__(ContactForceMeter)
    meter.history_substeps = 4
    model = SimpleNamespace(
        device="cpu", shape_label=("A", "bench"),
        body_label=("A", "bench"),
        shape_body=_array([0, 1], wp.int32),
        shape_world=_array([0, 0], wp.int32),
    )
    meter.bind(model, contact_max=4)
    return meter


def _contacts(force_n, count=1):
    forces = np.zeros((4, 6), dtype=np.float32)
    forces[0, 2] = force_n
    return SimpleNamespace(
        force=_array(forces, wp.spatial_vector),
        rigid_contact_count=_array([count], wp.int32),
        rigid_contact_max=4,
        rigid_contact_shape0=_array(
            [0, 0 if count > 1 else -1, -1, -1], wp.int32),
        rigid_contact_shape1=_array(
            [1, 1 if count > 1 else -1, -1, -1], wp.int32),
        rigid_contact_point0=_array([[0, 0, 0]] * 4, wp.vec3),
        rigid_contact_point1=_array([[0, 0, 0]] * 4, wp.vec3),
        rigid_contact_offset0=_array([[0, 0, 0]] * 4, wp.vec3),
        rigid_contact_offset1=_array([[0, 0, 0]] * 4, wp.vec3),
        rigid_contact_normal=_array([[0, 0, -1]] * 4, wp.vec3),
    )


def _state():
    return SimpleNamespace(body_q=_array(
        [[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]], wp.transform))


def test_substep_impulse_is_force_times_dt():
    meter = _meter()
    meter.after(_contacts(1000.0), _state(), 0.001)
    sample = meter.read().samples[0]
    assert sample.force_on_body0_world_n == pytest.approx((0.0, 0.0, 1000.0))
    assert sample.impulse_on_body0_ns == pytest.approx((0.0, 0.0, 1.0))
    assert sample.step_index == 0


def test_a_pulse_stays_in_one_substep_window():
    meter = _meter()
    meter.after(_contacts(1000.0), _state(), 0.001)
    meter.after(_contacts(0.0), _state(), 0.001)
    first, second = meter.read().samples
    assert first.impulse_on_body0_ns[2] == pytest.approx(1.0)
    assert second.impulse_on_body0_ns[2] == pytest.approx(0.0)
    assert second.step_index == 1


def test_multiple_contacts_are_not_aggregated():
    meter = _meter()
    meter.after(_contacts(10.0, count=2), _state(), 0.001)
    trace = meter.read()
    assert len(trace.samples) == 2
    assert trace.samples[0].shape0 == trace.samples[1].shape0 == 0


def test_missing_force_buffer_is_an_error():
    meter = _meter()
    contacts = _contacts(1.0)
    contacts.force = None
    with pytest.raises(RuntimeError, match="solved contact forces"):
        meter.after(contacts, _state(), 0.001)


def test_reset_clears_the_ring_and_clock():
    meter = _meter()
    meter.after(_contacts(10.0), _state(), 0.001)
    meter.reset()
    trace = meter.read()
    assert trace.samples == ()
    assert trace.substep_count == 0
    assert trace.time_s == 0.0
