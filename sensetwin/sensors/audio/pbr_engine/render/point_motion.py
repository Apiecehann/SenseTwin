"""Route stationary and tracked point replay by world."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from ..core.constants import C_AIR, SR
from ..core.polar import FirstOrder
from ..core.acoustic_frame import AcousticFrame
from ..physics.point_flight import DirectionalSum, emission, receive
from .coordinates import group_quaternions
from ..physics.posed_track import constant_pose, pose_at, validate_pose_track
from .listener import _specs
from .point_readout import (
    _compare, _finite, _retarded, playback, readout as stationary,
)


@dataclass(frozen=True)
class Motion:
    """Absolute group-space tracks, including both substep boundaries.

    Supply component ID to xyz + xyzw and microphone ID to xyz. Each
    track has either two measured boundaries or one row per sample plus
    the closing boundary. Component poses replace compiled placements.
    Directional microphones also supply world xyzw on the receive track.
    """

    sources: dict
    receivers: dict
    orientations: dict = field(default_factory=dict)


def _positions(track, count):
    values = np.array(track, float)
    if values.shape == (2, 3):
        values = np.linspace(*values, count + 1)
    if values.shape != (count + 1, 3):
        raise ValueError("missing receiver evidence")
    _subsonic(values)
    return values


def _subsonic(values):
    speeds = np.linalg.norm(np.diff(values, axis=0), axis=1) * SR
    if not np.all(speeds < C_AIR):
        raise ValueError("expected finite subsonic microphone positions")


def _poses(track, count):
    values = np.array(track, float)
    validate_pose_track(values)
    if len(values) == 2:
        times = np.linspace(0., 1., count + 1)
        endpoints = values
        values = np.column_stack(pose_at(endpoints, times, 1.))
        values[[0, -1]] = endpoints
    if len(values) != count + 1:
        raise ValueError("missing component evidence")
    values.setflags(write=False)
    return values


def _rotations(scene, count):
    tracks = scene.motion.orientations
    result = {}
    for spec in scene.microphones:
        if spec.model.polar_pressure != 1:
            result[spec.id] = _orientation(
                tracks.get(spec.id), scene.frame, count)
    return result


def _orientation(track, frame, count):
    if track is None:
        raise ValueError("missing microphone orientation")
    rotations = group_quaternions(
        np.asarray(track, float), AcousticFrame.from_record(frame))
    poses = np.column_stack((np.zeros((len(rotations), 3)), rotations))
    return _poses(poses, count)


def _tracks(scene, basis, count):
    data = scene.motion
    components = {e.id for item in basis.values()
                  for e in item.radiation_source.component_keys}
    names = {s.id for s in _specs(scene.microphones)}
    if data.sources.keys() != components:
        raise ValueError("missing or unknown component track")
    if not names or data.receivers.keys() != names:
        raise ValueError("missing or unknown microphone track")
    sources = {k: _poses(v, count) for k, v in data.sources.items()}
    receivers = {k: _positions(v, count) for k, v in data.receivers.items()}
    return Motion(sources, receivers, _rotations(scene, count))


def _canonical(row):
    q = row[3:]
    if q[np.argmax(abs(q))] < 0:
        q = -q
    return (*row[:3], *q)


def _geometry(scene, tracks, index):
    return (scene.frame, tuple(scene.microphones),
            {k: _canonical(v[index]) for k, v in tracks.sources.items()},
            {k: tuple(v[index]) for k, v in tracks.receivers.items()},
            {k: _canonical(v[index]) for k, v in tracks.orientations.items()})


def _channels(size):
    for i in range(size):
        unit = np.zeros(size, complex)
        unit[i] = 1
        yield i, 0, unit
        yield i, 1, unit * 1j


def _packet(batch, key, compiled, span, drives, initial, result, tracks):
    if getattr(result, "motion", None) is not None:
        motion = result.motion[key]
    else:
        motion = _replay(batch, key, compiled, span, drives, initial, result)
    locations = {tuple(v[0]) for k, v in tracks.receivers.items()
                 if k not in tracks.orientations and constant_pose(v)}
    return emission(span.start, compiled, motion, tracks.sources,
                    locations=locations)


def _replay(batch, key, compiled, span, drives, initial, result):
    bank = compiled.bank
    size = len(bank.mass_kg)
    jobs = playback(bank, key, span, drives.get(key, {}), initial[key],
                    _channels(size))
    batch.run(jobs.values())
    for job in jobs.values():
        _compare(job, result.terminal[key])
    motion = np.array([_retarded(jobs[key, i, 0])
                       + 1j * _retarded(jobs[key, i, 1])
                       for i in range(size)])
    return motion


def _moving(batch, basis, span, drives, initial, result, scenes, previous):
    (world, scene), = scenes.items()
    count = span.stop - span.start
    tracks = _tracks(scene, basis, count)
    opening = _geometry(scene, tracks, 0)
    _check(previous, world, opening)
    packets = tuple(
        _packet(batch, key, item, span, drives, initial, result, tracks)
        for key, item in basis.items() if len(item.bank.mass_kg))
    prior = _history(previous, world, tracks.receivers)
    polar = _sums(world, scene, tracks, count)
    pressure, pending = _arrivals(
        prior, packets, span.start, tracks.receivers, polar)
    weighted = {k: v.pressure for k, v in polar.items()}
    _finite(pressure)
    _finite(weighted)
    closing = {world: _geometry(scene, tracks, -1)}
    return {}, pressure, pending, closing, weighted


def _sums(world, scene, tracks, count):
    rotations = tracks.orientations
    return {(world, m.id): DirectionalSum(
        FirstOrder(m.model.polar_pressure), rotations[m.id][:-1, 3:],
        np.zeros(count))
        for m in scene.microphones if m.id in rotations}


def _arrivals(prior, packets, start, receivers, polar=None):
    polar = polar or {}
    pressure, pending = {}, {}
    for mic, history in prior.items():
        positions = receivers[mic[1]]
        pressure[mic], pending[mic] = _channel(
            history + packets, start, positions, polar.get(mic))
    return pressure, pending


def _channel(packets, start, positions, polar):
    pressure = np.zeros(len(positions) - 1)
    values = np.empty_like(pressure)
    pending = []
    location = _location(positions, polar)
    for packet in packets:
        timeline = packet.timelines.get(location)
        if timeline is not None:
            _apply(packet, timeline, start, pressure, pending)
            continue
        _add(packet, start, positions, values, polar, pending, pressure)
    return pressure, tuple(pending)


def _location(positions, polar):
    if polar is None and constant_pose(positions):
        return tuple(positions[0])
    return None


def _add(packet, start, positions, values, polar, pending, pressure):
    values.fill(0.)
    if receive(packet, start, positions, values, polar):
        pending.append(packet)
    pressure += values


def _apply(packet, samples, start, pressure, pending):
    offset = start - packet.start
    wave = samples[offset:offset + len(pressure)]
    pressure[:len(wave)] += wave
    if offset + len(pressure) < len(samples):
        pending.append(packet)


def _history(previous, world, receivers):
    expected = {(world, name): () for name in receivers}
    if previous is None:
        return expected
    history = _subset(previous.pending, world)
    if history.keys() != expected.keys():
        raise ValueError("missing point pressure history")
    return history


def _check(previous, world, opening):
    if previous is not None and previous.geometry[world] != opening:
        raise ValueError("expected stationary or continuous tracked scene")


def _world(batch, basis, span, drives, initial, result, scenes, previous):
    (world, scene), = scenes.items()
    if scene.motion is not None:
        return _moving(batch, basis, span, drives, initial, result,
                       scenes, previous)
    opening = scene.frame, tuple(scene.microphones)
    _check(previous, world, opening)
    pending = getattr(previous, "pending", {})
    prior = SimpleNamespace(pending=_subset(pending, world))
    fixed = stationary(batch, basis, span, drives, initial, result,
                       scenes, prior)
    return *fixed, {world: opening}, {}


def _subset(data, world):
    return {k: v for k, v in data.items() if k[0] == world}


def readout(batch, basis, span, drives, initial, result, scenes, previous):
    if previous is not None and previous.geometry.keys() != scenes.keys():
        raise ValueError("changed point worlds")
    outputs = {}, {}, {}, {}, {}
    _collect(outputs, batch, basis, span, drives, initial, result,
             scenes, previous)
    return outputs


def _collect(outputs, batch, basis, span, drives, initial, result,
             scenes, previous):
    for world, scene in scenes.items():
        selected = _subset(basis, world)
        rows = _world(batch, selected, span, drives, initial, result,
                      {world: scene}, previous)
        for destination, values in zip(outputs, rows):
            destination.update(values)
