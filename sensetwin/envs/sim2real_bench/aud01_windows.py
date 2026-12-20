"""Sparse PBF witnesses joined to independent liquid measurements in SI."""

from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    Surface, Wall, require, vector,
)

from .aud01_boundary import COUNT, SPACING, VOLUME


@dataclass(frozen=True)
class Measurement:
    particle: int
    boundary: str
    normal: tuple
    impulse_ns: tuple
    loss_j: float
    interface_start_m: tuple = ()
    interface_end_m: tuple = ()
    crossing_m3: float = 0.
    entrained_m3: float = 0.


@dataclass(frozen=True)
class Batch:
    start_s: float
    dt_s: float
    rows: tuple[Measurement, ...]
    jet: dict | None = None


def flow(frame):
    """Geometric transport only, with signs resolved by particle ID."""
    first = frame.before.region.numpy()
    last = frame.after.region.numpy()
    entered = np.flatnonzero((first != 2) & (last == 2))
    left = np.flatnonzero((first == 2) & (last != 2))
    out = np.flatnonzero((first == 0) & (last != 0))
    return dict(
        entries=entered.tolist(), departures=left.tolist(),
        kettle_exits=out.tolist(),
        net_cup_m3_s=(len(entered) - len(left)) * VOLUME * 1e-6
        / frame.dt_s,
    )


def projections(frame):
    """Resolve candidate particle IDs, never interpreting work as loss."""
    delta = frame.corrections_cm.numpy()
    return np.flatnonzero(np.any(delta, axis=(0, 2)))


def _read(endpoint, index):
    return dict(
        x=endpoint.x_cm.numpy()[index].tolist(),
        v=endpoint.v_cm_s.numpy()[index].tolist(),
        region=int(endpoint.region.numpy()[index]),
    )


def _track(frame, row):
    i = row.particle
    require(type(i) is int and 0 <= i < COUNT, "invalid particle")
    return dict(
        measurement=vars(row),
        before=_read(frame.before, i),
        after=_read(frame.after, i),
        candidate=frame.candidates_cm.numpy()[:, i].tolist(),
        correction=frame.corrections_cm.numpy()[:, i].tolist(),
    )


def capture(frame, batch):
    require(isinstance(batch, Batch), "missing measured liquid interval")
    require(batch.start_s == frame.start_s, "mistimed measurements")
    require(batch.dt_s == frame.dt_s, "measurement duration mismatch")
    return dict(
        start=batch.start_s, dt=batch.dt_s,
        kettle=list(frame.after.kettle_cm.p),
        cup=list(frame.fixed_cup_cm),
        velocity=frame.kettle_cm_s.tolist(),
        spin=frame.kettle_rad_s.tolist(),
        **flow(frame),
        **({} if batch.jet is None else dict(jet=batch.jet)),
        tracks=[_track(frame, row) for row in batch.rows],
    )


def _surface(row, track, dt):
    require(0 < row.crossing_m3 <= VOLUME * 1e-6,
            "crossing exceeds particle volume")
    a = vector(row.interface_start_m)
    b = vector(row.interface_end_m)
    x = vector(track["before"]["x"]) / 100 - a
    y = vector(track["after"]["x"]) / 100 - b
    normal = vector(row.normal)
    require(x @ normal > 0 >= y @ normal, "no surface entry")
    fraction = (x @ normal) / ((x - y) @ normal)
    offset = x + fraction * (y - x)
    require(np.linalg.norm(offset) <= SPACING / 200,
            "unregistered interface")
    return (b - a) / dt, a + fraction * (b - a)


def _wall(row, track, window):
    require(row.boundary in ("cup", "kettle"), "unknown wall")
    correction = np.asarray(track["correction"])
    candidate = np.asarray(track["candidate"])
    loads = correction @ vector(row.normal)
    i = loads.argmax()
    point = candidate[i] + correction[i]
    # Reject subtraction roundoff from cup-local coordinate conversion.
    scale = max(np.linalg.norm(candidate[i]), np.linalg.norm(window["cup"]))
    require(loads[i] > 4 * np.finfo(np.float32).eps * scale,
            "missing resolved wall projection")
    require(point[2] > SPACING / 2, "ambiguous ground interaction")
    cup = np.linalg.norm(candidate[i] - vector(window["cup"])) < 13.
    arm = point - vector(window["kettle"])
    kettle = np.linalg.norm(candidate[i] - window["kettle"]) < 11.5
    require(cup != kettle, "ambiguous vessel projection")
    require(cup == (row.boundary == "cup"), "wrong vessel")
    if cup:
        return np.zeros(3), point / 100
    velocity = vector(window["velocity"]) + np.cross(window["spin"], arm)
    return velocity / 100, point / 100


def transfer(index, window, track):
    row = Measurement(**track["measurement"])
    identity = f"{index}/{row.particle}"
    kind = Wall
    fields = {}
    if row.boundary == "surface":
        velocity, point = _surface(row, track, window["dt"])
        kind = Surface
        fields = dict(crossing_m3=row.crossing_m3,
                      entrained_m3=row.entrained_m3)
    else:
        velocity, point = _wall(row, track, window)
    result = kind.from_interval(
        identity, row.normal, row.impulse_ns, row.loss_j,
        before=vector(track["before"]["v"]) / 100,
        after=vector(track["after"]["v"]) / 100,
        boundary_before=velocity, boundary_after=velocity, **fields,
    )
    result.drives()
    return result, point
