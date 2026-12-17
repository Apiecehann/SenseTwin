"""Compiled measured-impact source energy and geometry contracts."""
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
    ImpactTransientInput, _FULL_FIELD_SCALE, build_impact_transient,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, _registered_sources, active_listener,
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


@pytest.fixture(autouse=True)
def _listener_state():
    listener_token = active_listener.set(None)
    sources_token = _registered_sources.set(())
    try:
        yield
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(listener_token)


def _pressure(energy=1.0e-4):
    pressure = np.array([0.0, 0.25, 1.0, 0.25, 0.0])
    return pressure * np.sqrt(energy / _energy(pressure))


def _input(energy=0.001, pressure=None, position=(0.0, 0.0, 0.0),
           normal=(0.0, 0.0, 1.0), time_s=0.01):
    return ImpactTransientInput(
        energy, ("hardwood", "steel"), normal, position, time_s,
        _pressure() if pressure is None else pressure)


def _energy(pressure):
    return float(np.sum(pressure ** 2) * _FULL_FIELD_SCALE)


def _render(transient, n=48000):
    audio = np.zeros(n)
    transient.render_into(audio)
    return audio


def test_compiled_source_waveform_and_energy_are_preserved():
    pressure = _pressure()
    transient = build_impact_transient((_input(pressure=pressure),))
    event = transient.events[0]
    np.testing.assert_array_equal(event.pressure, pressure)
    assert event.radiated_j == pytest.approx(_energy(pressure))
    assert event.reserved_j == 0.0
    assert not hasattr(transient, "eta")


def test_modal_reservation_never_changes_measured_direct_waveform():
    pressure = _pressure(0.0008)
    transient = build_impact_transient((_input(pressure=pressure),))
    calibrated = transient.calibrate((0.0004,)).events[0]
    assert calibrated.reserved_j == pytest.approx(0.0004)
    assert calibrated.radiated_j == pytest.approx(0.0008)
    np.testing.assert_array_equal(calibrated.pressure, pressure)
    quiet = transient.calibrate((0.001,)).events[0]
    assert quiet.radiated_j == pytest.approx(0.0008)
    np.testing.assert_array_equal(quiet.pressure, pressure)


def test_reserved_energy_cannot_erase_direct_radiation():
    transient = build_impact_transient((_input(),))
    for reserved in (0.001, 0.002):
        quiet = transient.calibrate((reserved,))
        assert quiet.events[0].radiated_j == pytest.approx(0.0001)
        assert np.any(quiet.events[0].pressure != 0.0)
        assert np.any(_render(quiet) != 0.0)


def test_compiled_source_length_is_not_resynthesized():
    pressure = _pressure()
    event = build_impact_transient((_input(pressure=pressure),)).events[0]
    assert event.samples == len(pressure)
    assert event.pressure[0] == event.pressure[-1] == 0.0


def test_compiled_source_is_deterministic():
    first = build_impact_transient((_input(),)).calibrate((0.0001,))
    second = build_impact_transient((_input(),)).calibrate((0.0001,))
    np.testing.assert_array_equal(first.events[0].pressure,
                                  second.events[0].pressure)
    np.testing.assert_array_equal(_render(first), _render(second))


def test_listener_geometry_has_distance_delay_and_directivity():
    distance = 2.0
    transient = build_impact_transient((
        _input(position=(0.0, 0.0, 0.0)),))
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


def test_signed_dipole_polarity_and_full_space_energy():
    """Opposite hemispheres reverse phase; angular energy is isotropic/3."""
    pressure = _pressure(0.0003)
    transient = build_impact_transient((_input(pressure=pressure),))
    distance = 2.0
    rendered = []
    for sign in (-1.0, 1.0):
        listener = _listener((0.0, 0.0, sign * distance))
        token = active_listener.set(listener)
        try:
            rendered.append(_render(transient))
        finally:
            active_listener.reset(token)
    onset = round(0.01 * SR) + round(distance * SR / C_AIR)
    stop = onset + len(pressure)
    np.testing.assert_allclose(rendered[0][onset:stop],
                               -rendered[1][onset:stop], atol=1e-15)
    from sensetwin.sensors.audio.pbr_engine.render.rigid.radiation import (
        dipole_directivity,
    )
    directions = np.array([[1., 0., 0.], [-1., 0., 0.],
                           [0., 1., 0.], [0., -1., 0.],
                           [0., 0., 1.], [0., 0., -1.]])
    directivity = dipole_directivity(
        SimpleNamespace(positions=directions), np.zeros(3), (0., 0., 1.),
        0, len(directions))
    assert np.mean(directivity**2) == pytest.approx(1.0 / 3.0)


def test_missing_or_unphysical_compiled_sources_fail_closed():
    with pytest.raises(ValueError, match="event energy"):
        build_impact_transient((_input(energy=-1.0),))
    with pytest.raises(ValueError, match="source position"):
        build_impact_transient((_input(position=(0.0, 0.0)),))
    with pytest.raises(ValueError, match="compiled direct source"):
        build_impact_transient((_input(pressure=np.zeros(0)),))
    with pytest.raises(ValueError, match="positive energy"):
        build_impact_transient((_input(pressure=np.zeros(4)),))
    with pytest.raises(ValueError, match="exceeds event energy"):
        build_impact_transient((_input(energy=1.0e-12),))
    with pytest.raises(ValueError, match="finite"):
        build_impact_transient((_input(pressure=np.array([np.nan])),))


def test_modeless_prepared_render_uses_compiled_transient():
    transient = build_impact_transient((_input(),))
    prepared = PreparedGroupRender(
        SimpleNamespace(), SimpleNamespace(contacts=()), 48000, 0, True,
        (), None, None, None, None, None, {}, True, transient)
    audio = prepared.render_raw(object())[0]
    assert np.any(audio != 0.0)
    assert np.all(np.isfinite(audio))


def test_calibration_preserves_the_shared_prepared_render_state():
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
    assert prepared.direct_transient is transient
    assert prepared.direct_transient.events[0].reserved_j == 0.0


def test_overlapping_same_owner_pulses_are_attenuated_coherently():
    items = []
    for index in range(2):
        sign = 1.0 if index == 0 else -1.0
        transient = build_impact_transient((_input(pressure=sign*_pressure(
            0.0008)),))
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
    assert _energy(audio) <= 2.0 * 0.001
    assert sum(item.direct_transient.events[0].radiated_j
               for item in items) <= 2.0 * 0.001


def test_ledger_reports_physical_efficiency_and_rejects_over_cap():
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
    row = transient_ledger((prepared,), direct, modal, owners)["A"]
    assert row["modal_radiated_j"] == pytest.approx(0.00002)
    assert row["direct_radiated_j"] == pytest.approx(0.0001)
    assert row["impact_cap_j"] == pytest.approx(0.001)
    assert row["direct_efficiency"] == pytest.approx(0.1)
    assert row["impact_eta"] == pytest.approx(0.12)
    excessive = ((0, ((0, 0),), "A", SimpleNamespace(radiated=0.00099), 0.0),)
    with pytest.raises(ModalEnergyError, match="event energy"):
        transient_ledger((prepared,), excessive, modal, owners)


def _listener(position):
    pose = MicrophonePose(position, (0.0, 0.0, 0.0, 1.0))
    spec = MicrophoneSpec("mic", pose)
    positions = np.broadcast_to(position, (48000, 3))
    quaternions = np.broadcast_to(pose.quaternion_xyzw, (48000, 4))
    return ListenerContext(spec, positions, quaternions, False)
