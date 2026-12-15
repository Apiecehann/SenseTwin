"""Calibrated measured-impact transient energy and geometry contracts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.group_prepared import (
    PreparedGroupRender,
)
from sensetwin.sensors.audio.pbr_engine.render.impact_transient import (
    IMPACT_ETA, ImpactTransientInput, _FULL_FIELD_SCALE, build_impact_transient,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener,
)
from sensetwin.sensors.audio.pbr_engine.render.impact_transient_audit import (
    calibrate_transients, transient_ledger,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap,
)


def _input(energy=0.001, duration=0.001, position=(0.0, 0.0, 0.0),
           normal=(0.0, 0.0, 1.0), time_s=0.01):
    return ImpactTransientInput(
        energy, ("hardwood", "steel"), normal, position, time_s, duration)


def _energy(pressure):
    return float(np.sum(pressure ** 2) * _FULL_FIELD_SCALE)


def _render(transient, n=48000):
    audio = np.zeros(n)
    transient.render_into(audio)
    return audio


def test_energy_cap_is_strict_and_default_efficiency_is_configurable():
    transient = build_impact_transient((_input(),))
    event = transient.events[0]
    assert event.radiated_j == pytest.approx(IMPACT_ETA * 0.001)
    assert _energy(event.pressure) <= IMPACT_ETA * 0.001
    zero = build_impact_transient((_input(),), eta=0.0)
    assert _energy(zero.events[0].pressure) == 0.0


def test_reserved_energy_at_or_above_event_energy_gives_silence():
    transient = build_impact_transient((_input(),))
    for reserved in (0.001, 0.002):
        quiet = transient.calibrate((reserved,))
        assert quiet.events[0].radiated_j == 0.0
        assert np.all(quiet.events[0].pressure == 0.0)
        assert np.all(_render(quiet) == 0.0)


def test_modal_reservation_reduces_direct_without_double_counting():
    transient = build_impact_transient((_input(),)).calibrate((0.00004,))
    direct = transient.events[0].radiated_j
    assert 0.00004 + direct <= IMPACT_ETA * 0.001
    assert direct == pytest.approx(IMPACT_ETA * 0.001 - 0.00004)
    quiet = build_impact_transient((_input(),)).calibrate((0.0004,))
    assert quiet.events[0].radiated_j == 0.0


@pytest.mark.parametrize("duration,expected", [
    (0.0, 0.005), (0.001, 0.005), (0.003, 0.012), (0.02, 0.025),
])
def test_pulse_duration_is_clamped_and_fixed_length(duration, expected):
    event = build_impact_transient((_input(duration=duration),)).events[0]
    assert event.samples == round(expected * SR)
    assert event.pressure[0] == event.pressure[-1] == 0.0
    assert np.all(event.pressure >= 0.0)


def test_modeless_event_has_nonzero_bounded_pressure():
    event = build_impact_transient((_input(),)).events[0]
    assert np.any(event.pressure > 0.0)
    assert np.all(np.isfinite(event.pressure))
    assert float(np.max(event.pressure)) == pytest.approx(
        np.max(event.envelope) * np.sqrt(
            IMPACT_ETA * 0.001 / (_FULL_FIELD_SCALE
                                  * np.sum(event.envelope ** 2))))


def test_transient_is_deterministic():
    first = build_impact_transient((_input(),)).calibrate((0.0001,))
    second = build_impact_transient((_input(),)).calibrate((0.0001,))
    np.testing.assert_array_equal(first.events[0].pressure,
                                  second.events[0].pressure)
    np.testing.assert_array_equal(_render(first), _render(second))


def test_listener_geometry_has_distance_delay_and_directivity():
    distance = 2.0
    transient = build_impact_transient((_input(position=(0.0, 0.0, 0.0)),))
    listener = _listener((0.0, 0.0, distance))
    token = active_listener.set(listener)
    try:
        near = _render(transient)
    finally:
        active_listener.reset(token)
    onset = round(0.01 * SR)
    arrival = onset + round(distance * SR / C_AIR)
    assert np.all(near[:arrival] == 0.0)
    assert np.max(near) > 0.0
    delay = distance * SR / C_AIR
    axis = np.arange(transient.events[0].samples)
    expected = np.interp(axis - delay + round(delay), axis,
                         transient.events[0].pressure) / distance
    local = near[arrival:arrival + len(expected)]
    np.testing.assert_allclose(local, expected, rtol=2.0e-3, atol=1.0e-12)
    sideways = build_impact_transient((
        _input(normal=(1.0, 0.0, 0.0)),))
    token = active_listener.set(listener)
    try:
        assert np.all(_render(sideways) == 0.0)
    finally:
        active_listener.reset(token)


def test_invalid_inputs_fail_closed():
    with pytest.raises(ValueError, match="efficiency"):
        build_impact_transient((_input(),), eta=1.0)
    with pytest.raises(ValueError, match="event energy"):
        build_impact_transient((_input(energy=-1.0),))
    with pytest.raises(ValueError, match="source position"):
        build_impact_transient((_input(position=(0.0, 0.0)),))
    with pytest.raises(ValueError, match="contact duration"):
        build_impact_transient((_input(duration=float("nan")),))
    with pytest.raises(ValueError, match="pressure must be finite"):
        build_impact_transient((_input(energy=1.0e308),))


def test_modeless_prepared_render_uses_transient_without_radiation_plan():
    transient = build_impact_transient((_input(),))
    prepared = PreparedGroupRender(
        SimpleNamespace(), SimpleNamespace(contacts=()), 48000, 0, True,
        (), None, None, None, None, None, {}, True, transient)
    audio = prepared.render_raw(object())[0]
    assert np.any(audio != 0.0)
    assert np.all(np.isfinite(audio))


def test_calibration_updates_the_shared_prepared_render_state():
    transient = build_impact_transient((_input(),))
    member = SimpleNamespace(id="A")
    compiled = SimpleNamespace(group=SimpleNamespace(members=(member,)))
    bank = SimpleNamespace(per_event_pickup_gains=np.ones((1, 1)))
    contact = SimpleNamespace(port_b="A.element.p")
    prepared = SimpleNamespace(
        plan=SimpleNamespace(groups=(compiled,), events=(
            SimpleNamespace(contact=contact),)), banks=(bank,),
        direct_transient=transient)
    owners = OwnerMap(())
    owners.register(("A",))
    calibrated = calibrate_transients(
        (prepared,), {"A": SimpleNamespace(radiated=0.00002)}, owners)
    assert calibrated[0] is prepared
    assert prepared.direct_transient is not transient
    assert prepared.direct_transient.events[0].reserved_j == pytest.approx(
        0.00002)


def test_overlapping_same_owner_pulses_are_attenuated_coherently():
    items = []
    for _index in range(2):
        transient = build_impact_transient((_input(),))
        contact = SimpleNamespace(port_b="A.element.p",
                                  collision_id="shared")
        event = SimpleNamespace(energy_j=0.001, contact=contact)
        items.append(SimpleNamespace(
            plan=SimpleNamespace(events=(event,), groups=()), banks=(),
            direct_transient=transient))
    owners = OwnerMap(())
    owners.register(("A",))
    calibrate_transients(items, {}, owners)
    audio = np.zeros(48000)
    for item in items:
        item.direct_transient.render_into(audio)
    assert _energy(audio) <= 2.0 * IMPACT_ETA * 0.001
    assert sum(item.direct_transient.events[0].radiated_j
               for item in items) <= 2.0 * IMPACT_ETA * 0.001


def test_ledger_separates_modal_and_direct_and_rejects_over_cap():
    transient = build_impact_transient((_input(),)).calibrate((0.00002,))
    contact = SimpleNamespace(port_b="A.element.p")
    event = SimpleNamespace(energy_j=0.001, contact=contact)
    prepared = SimpleNamespace(
        plan=SimpleNamespace(events=(event,)),
        impact=SimpleNamespace(contacts=(SimpleNamespace(time_s=0.01),)),
        direct_transient=transient)
    owners = OwnerMap(())
    owners.register(("A",))
    modal = {"A": SimpleNamespace(radiated=0.00002)}
    audit = SimpleNamespace(radiated=transient.events[0].radiated_j)
    direct = ((0, ((0, 0),), "A", audit, 0.0),)
    rows = transient_ledger((prepared,), direct, modal, owners)
    row = rows["A"]
    assert row["modal_radiated_j"] == pytest.approx(0.00002)
    assert row["direct_radiated_j"] == pytest.approx(0.00008)
    assert row["direct_efficiency"] == pytest.approx(0.08)
    quiet = build_impact_transient((_input(),)).calibrate((0.0002,))
    prepared.direct_transient = quiet
    with pytest.raises(ModalEnergyError, match="calibrated efficiency"):
        transient_ledger((prepared,), direct,
                         {"A": SimpleNamespace(radiated=0.0002)}, owners)


def _listener(position):
    pose = MicrophonePose(position, (0.0, 0.0, 0.0, 1.0))
    spec = MicrophoneSpec("mic", pose)
    positions = np.broadcast_to(position, (48000, 3))
    quaternions = np.broadcast_to(pose.quaternion_xyzw, (48000, 4))
    return ListenerContext(spec, positions, quaternions, False)
