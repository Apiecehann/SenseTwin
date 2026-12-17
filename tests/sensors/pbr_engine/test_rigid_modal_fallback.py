"""Python modal fallback reduced-mass, seating and direct invariants."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener,
)
from sensetwin.sensors.audio.pbr_engine.render.spatial import _registered_sources
from sensetwin.sensors.audio.pbr_engine.render.rigid.modal import (
    render_modal_impacts,
)


@pytest.fixture(autouse=True)
def _listener_state():
    listener_token = active_listener.set(None)
    sources_token = _registered_sources.set(())
    try:
        yield
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(listener_token)


def _bank():
    return ModalBank(
        np.array([800.0]), np.array([0.1]), np.array([0.2]),
        np.array([0.3 + 0.1j]), np.ones((1, 1)), ("mode",),
        np.array([0.01]),
    )


def _event():
    return SimpleNamespace(
        time_s=0.001, energy_j=0.01, v_impact_m_s=1.0,
        mass_eff_kg=0.4, tau_c_s=0.001,
    )


def _material():
    return SimpleNamespace(density_kg_m3=7800.0, contact_modulus_pa=2.0e11,
                           poisson=0.3)


def test_fallback_uses_compiled_reduced_mass_not_caller_mass():
    first = render_modal_impacts(
        _bank(), (_event(),), 4800, 1.0, _material(), _material(),
        include_direct=False)
    second = render_modal_impacts(
        _bank(), (_event(),), 4800, 3.0, _material(), _material(),
        include_direct=False)
    np.testing.assert_array_equal(first, second)


def test_fallback_applies_native_seating_decay():
    bank = _bank()
    event = _event()
    full = render_modal_impacts(
        bank, (event,), 4800, 1.0, _material(), _material(),
        include_direct=False)
    silent = render_modal_impacts(
        bank, (event,), 4800, 1.0, _material(), _material(),
        include_direct=False, seating=np.zeros(4800))
    assert np.any(full != 0.0)
    assert np.all(silent == 0.0)


def test_direct_fallback_is_invariant_to_modal_bank():
    event = _event()
    empty = ModalBank(
        np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
        np.zeros((1, 0)), (), np.zeros(0))
    first = render_modal_impacts(
        empty, (event,), 4800, 1.0, _material(), _material())
    second = render_modal_impacts(
        empty, (event,), 4800, 3.0, _material(), _material())
    np.testing.assert_array_equal(first, second)
    assert np.any(first != 0.0)
    assert np.all(np.isfinite(first))


def test_fallback_rejects_misaligned_seating():
    with pytest.raises(ValueError, match="seating"):
        render_modal_impacts(
            _bank(), (_event(),), 4800, 1.0, _material(), _material(),
            seating=np.ones(10))


def test_held_receiver_rejects_unsupported_listener_geometry():
    from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
    from sensetwin.sensors.audio.pbr_engine.render.rigid.prepared import (
        PreparedImpact,
    )
    prepared = PreparedImpact(
        SimpleNamespace(punch_mass_kg=1.0), np.ones(4), np.zeros((1, 6)),
        np.zeros((1, 2)), np.zeros((1, 2)), ())
    token = active_listener.set(object())
    try:
        with pytest.raises(ValueError, match="unsupported"):
            prepared.render_into(object(), np.zeros(4))
    finally:
        active_listener.reset(token)


def test_direct_moving_listener_uses_absolute_retarded_source_indices():
    """A nonzero onset keeps its analytic delay for a receding listener."""
    event = _event()
    event.time_s = 0.01
    event.position_m = (0.0, 0.0, 0.0)
    event.normal = (1.0, 0.0, 0.0)
    empty = ModalBank(
        np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
        np.zeros((1, 0)), (), np.zeros(0))
    n_samples = 4800
    token = active_listener.set(None)
    try:
        source = render_modal_impacts(
            empty, (event,), n_samples, 1.0, _material(), _material())
    finally:
        active_listener.reset(token)

    speed = 0.5
    initial_distance = 1.0
    times = np.arange(n_samples) / SR
    positions = np.column_stack((
        initial_distance + speed * times, np.zeros(n_samples),
        np.zeros(n_samples)))
    quaternions = np.broadcast_to((0.0, 0.0, 0.0, 1.0), (n_samples, 4))
    listener = ListenerContext(
        MicrophoneSpec("mic", MicrophonePose(positions[0])), positions,
        quaternions, True)
    token = active_listener.set(listener)
    try:
        actual = render_modal_impacts(
            empty, (event,), n_samples, 1.0, _material(), _material())
    finally:
        active_listener.reset(token)

    arrival_s = (event.time_s + initial_distance / C_AIR) / (1 - speed / C_AIR)
    axis = np.arange(n_samples)
    retarded_axis = ((1 - speed / C_AIR) * axis
                     - initial_distance * SR / C_AIR)
    distance = initial_distance + speed * times
    expected = np.interp(retarded_axis, axis, source, left=0.0, right=0.0)
    expected /= distance
    np.testing.assert_allclose(actual, expected, rtol=2.0e-12, atol=1.0e-15)
    assert np.all(actual[:int(np.floor(arrival_s * SR))] == 0.0)
