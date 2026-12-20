"""Check fixed receiver timelines against window-by-window propagation."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.polar import FirstOrder
from sensetwin.sensors.audio.pbr_engine.physics import point_flight as flight
from sensetwin.sensors.audio.pbr_engine.physics.point_flight_fixed import (
    prepare,
)
from sensetwin.sensors.audio.pbr_engine.render.point_motion import _channel
from test_point_trial import scene


def _packet(speed):
    rng = np.random.default_rng(42)
    points = rng.normal(size=(400, 3)) * .02
    angles = np.arange(9) * speed / SR
    pose = np.zeros((9, 7))
    pose[:, 0] = angles
    pose[:, 3] = np.sin(angles)
    pose[:, 6] = np.cos(angles)
    gains = rng.normal(size=(6, len(points)))
    gains[gains < .8] = 0.
    nodes = flight._Nodes(points, gains, pose)
    omega = np.arange(1., 7.) * 6000
    states = rng.normal(size=(2, 6, 8))
    motion = states[0] + 1j * states[1]
    return flight.Emission(8, motion, omega, omega * .01, (nodes,))


def _prepared(packet, location):
    wave = prepare(packet, location)
    assert wave is not None
    assert not wave.flags.writeable
    return replace(packet, timelines={location: wave})


@pytest.mark.parametrize("speed", [0., .03, -17.])
@pytest.mark.parametrize("scale", [0., 1.e-40, 1.])
def test_timeline_ownership_and_pressure(speed, scale):
    location = (.24, .09, 0.)
    positions = np.tile(location, (9, 1))
    packet = _packet(speed)
    packet = replace(packet, motion=packet.motion * scale)
    ready = _prepared(packet, location)
    for start in range(packet.start, 80, 8):
        raw, pending = _channel((packet,), start, positions, None)
        actual, kept = _channel((ready,), start, positions, None)
        np.testing.assert_array_equal(actual, raw)
        assert len(kept) == len(pending)
        assert all(p is ready for p in kept)


def test_change_receiver_and_retry():
    location = (.24, .09, 0.)
    packet = _packet(.2)
    ready = _prepared(packet, location)
    fixed = np.tile(location, (9, 1))
    moving = np.linspace(location, (.25, .09, 0.), 9)
    prior = _channel((ready,), 40, fixed, None)[0]
    actual = _channel((ready,), 40, moving, None)[0]
    expected = _channel((packet,), 40, moving, None)[0]
    assert np.any(actual != prior)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(_channel((ready,), 40, fixed, None)[0],
                                  prior)


def _directional(packet, location):
    rotations = np.tile((0., 0., 0., 1.), (8, 1))
    polar = flight.DirectionalSum(FirstOrder(.5), rotations, np.zeros(8))
    wave, _ = _channel((packet,), 40, np.tile(location, (9, 1)), polar)
    return wave, polar.pressure


def test_directional_keeps_individual_arrivals():
    location = (.24, .09, 0.)
    packet = _packet(.2)
    prepared = _prepared(packet, location)
    expected = _directional(packet, location)
    assert np.any(expected[0] != expected[1])
    np.testing.assert_array_equal(_directional(prepared, location), expected)


@pytest.mark.parametrize("delay", [0., 32., 3000.25])
def test_fallback_to_window_solver(delay):
    packet = _packet(0.)
    surface, = packet.surfaces
    surface.points.fill(0.)
    assert prepare(packet, (delay * C_AIR / SR, 0., 0.)) is None


def test_cached_projection_still_checks_pose_and_basis(scene):
    compiled = scene.plan.groups[0].compiled
    source = compiled.radiation_source
    track = _packet(.2).surfaces[0].pose
    poses = {k.id: track for k in source.component_keys}
    motion = np.ones((len(source.frequencies), 8), complex)

    def build(item):
        return flight.emission(0, item, motion, poses, locations=set())

    first = build(compiled)
    retry = build(compiled)
    assert first.surfaces[0].gains is retry.surfaces[0].gains
    altered = replace(source, blocks=tuple(-b for b in source.blocks))
    changed = build(replace(compiled, radiation_source=altered))
    np.testing.assert_array_equal(changed.surfaces[0].gains,
                                  -first.surfaces[0].gains)
    poses.update(dict.fromkeys(poses, _packet(C_AIR * 2).surfaces[0].pose))
    with pytest.raises(ValueError, match="subsonic"):
        build(compiled)
