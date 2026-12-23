"""Recover A04 strike and sliding inputs on the measured solver clock."""

from collections import defaultdict
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.contact_work import impulse_work_j
from sensetwin.sensors.audio.pbr_engine.render.point_reconstruction import (
    _approach, _motion, _paths,
)

from .audio_activity import pair_sample
from .audio_contact_geometry import _contact_endpoints
from .audio_impact import ContactImpact, ContactImpactDetector
from .audio_work import ContactWork, append_work


@dataclass(frozen=True)
class SolvedStrike(ContactImpact):
    surfaces: tuple = ()


@dataclass(frozen=True)
class Specimen:
    material: str
    mass_kg: float
    radius_m: float


# Authored masses and contact scales of the blade bevel and patty foot.
BLADE = Specimen("stainless_steel", .062, .00016)
PATTY = Specimen("hardwood", .026, .0081)
PLATE = SimpleNamespace(material="ceramic")


def specimen(pair):
    if pair == "blade_plate":
        return BLADE
    if pair == "patty_target":
        return PATTY
    raise ValueError("unsupported A04 contact pair")


def enabled(specs, data):
    return bool(specs and set(specs) <= {"blade_plate", "patty_target"}
                and "fault_count" in data)


def drive(observer, episodes, arrays, dt, data):
    """Choose one evidence source for this increment, including silence."""
    if not enabled(observer.specs, data):
        append_work(observer, episodes, arrays, dt)
        return
    _solve(observer, episodes, dt, data)


def _solve(observer, episodes, dt, data):
    work = impulse_work_j(data)
    groups = _groups(observer.specs, data, work)
    for world, episode in enumerate(episodes):
        observer.events[world] = []
        start = episode.context.time_s
        for name in observer.specs:
            _advance(observer, world, name, groups, start, dt, data)


def _advance(observer, world, name, groups, start, dt, data):
    detectors = observer.solved.setdefault(world, {})
    first = name not in detectors
    detector = detectors.setdefault(name, ContactImpactDetector())
    for step in data["substep_index"]:
        points = groups[world, name, step]
        time = start + int(step) * dt
        event = _observe(detector, points, name, time, first)
        first = False
        if event is not None:
            observer.events[world].append(event)
        _friction(observer.friction[world], points, time, dt, name)


def _groups(specs, data, work):
    groups = defaultdict(list)
    indices = np.repeat(data["substep_index"], data["point_count"])
    for i, step in enumerate(indices):
        for name, endpoints in specs.items():
            _append(groups, name, endpoints, data, work[i], i, step)
    return groups


def _append(groups, name, endpoints, data, work, i, step):
    shapes = int(data["shape0"][i]), int(data["shape1"][i])
    matched = _contact_endpoints(*shapes, *endpoints)
    if matched is None:
        return
    normal = data["normal_a_to_b"][i].astype(float)
    load = -float(normal @ data["force_on_body0_world_n"][i])
    load /= np.linalg.norm(normal)
    if load <= 0:
        return
    _loaded(groups, name, data, work, i, step, matched, load)


def _loaded(groups, name, data, work, i, step, matched, load):
    world = int(data["world"][i])
    shapes = matched[:2]
    point = SimpleNamespace(ordinal=i, shapes=shapes, world=world)
    faces = (specimen(name), PLATE)
    axial, tangent = _motion(data, i)
    sides = faces[::-1] if matched[2] else faces
    paths = _paths(data, point, tangent, sides)
    dt = float(data["duration_s"][step])
    delay = _delay(data, i, axial[0])
    if delay >= dt:
        return
    energy = _compression(axial, load, dt)
    groups[world, name, step].append(SimpleNamespace(
        load=load, world=world, energy=float(energy), delay=float(delay),
        speed=float(axial[0]), slip=float(np.linalg.norm(tangent[0])),
        position=data["point_world_m"][i].astype(float),
        work=np.maximum(0., -work[1:]), paths=tuple(map(_face, paths)),
        traction=_traction(data, i, matched[2], dt)))


def _traction(data, i, reverse, dt):
    n = data["normal_a_to_b"][i].astype(float)
    n /= np.linalg.norm(n)
    return dict(
        reverse=bool(reverse), dt_s=dt,
        bodies=[int(data[key][i]) for key in ("body0", "body1")],
        normal=n.tolist(),
        force=data["force_on_body0_world_n"][i].tolist(),
        rotations=[data[key][i, 3:].tolist() for key in ("pose0", "pose1")],
    )


def _surface(p):
    return dict(load=p.load, world=p.world, work=p.work.tolist(),
                faces=p.paths, delay_s=p.delay,
                position=p.position.tolist(), **p.traction)


def _face(path):
    return dict(shape=path.shape, material=path.material,
                anchor=list(map(float, path.anchor)),
                before=list(map(float, path.before)),
                after=list(map(float, path.after)))


def _delay(data, index, speed):
    if speed > 0:
        return _approach(data, index, speed)
    if data["gap_valid"][index] and data["signed_gap_m"][index] > 0:
        return np.inf
    return 0.


def _compression(axial, load, dt):
    before, after = map(float, axial)
    if before <= 0 or after >= before:
        return 0.
    # Fraction of the measured impulse applied before velocity reverses.
    fraction = before / (before - min(0., after))
    mean = .5 * (before + max(0., after))
    return load * dt * fraction * mean


def _center(points):
    return tuple(np.average([p.position for p in points], axis=0,
                            weights=[p.load for p in points]))


def _observe(detector, points, name, time, first):
    loaded = [p for p in points if p.energy > 0.]
    speed = max((p.speed for p in loaded), default=0.)
    load = sum(p.load for p in points)
    slip = max((p.slip for p in points), default=0.)
    sample = pair_sample(name, load, time, speed, slip, 0., first)
    event = detector.observe(sample)
    if event is None:
        return None
    strike = replace(event, time_s=time + min(p.delay for p in loaded),
                     energy_j=sum(p.energy for p in loaded),
                     position_m=_center(loaded), source="solver")
    return SolvedStrike(**vars(strike), surfaces=tuple(map(_surface, loaded)))


def _friction(records, points, time, dt, name):
    active = [p for p in points if p.work.any()]
    if not active:
        return
    surfaces = tuple(map(_surface, active))
    work = np.sum([p.work for p in active], axis=0)
    slip = np.average([p.slip for p in active], weights=[
        p.load for p in active])
    records.append(ContactWork(time, dt, name, _center(active), *work,
                               slip, 0., 0., surfaces))
