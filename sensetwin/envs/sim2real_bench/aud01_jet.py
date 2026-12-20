"""Estimate first arrivals at a slow water neighbour or the mug floor."""

import numpy as np
from scipy.spatial import cKDTree

from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    require,
)

from .aud01_boundary import COUNT, SPACING, VOLUME, radii
from .aud01_windows import Batch

H = 2.65 * SPACING
MASS = .001 * VOLUME


def _floor(frame, ids):
    delta = frame.corrections_cm.numpy()[:, ids, 2]
    peak = np.argmax(delta, axis=0)
    load = delta[peak, np.arange(len(ids))]
    point = frame.candidates_cm.numpy()[peak, ids].astype(float)
    local = point - np.array(frame.fixed_cup_cm)
    kettle = point - np.array(frame.after.kettle_cm.p)
    height = local[:, 2] + load
    valid = (
        (load > .0001)
        & (np.abs(height - .8 - SPACING / 2) < .00001)
        & (np.linalg.norm(local[:, :2], axis=1) < 3.)
        & (np.linalg.norm(kettle, axis=1) > 11.51)
    )
    return valid, point, load


def _contacts(frame, inside, ids, v, end):
    floor, point, load = _floor(frame, ids)
    pos = frame.before.x_cm.numpy().astype(float)
    slow = np.flatnonzero(inside & (np.abs(v[:, 2]) < 25))
    tree = cKDTree(pos[slow])
    d, ix = tree.query(pos[ids], distance_upper_bound=H)
    other = np.append(slow, 0)[ix]
    pool = (d < H) & (pos[other, 2] <= pos[ids, 2])
    good = floor | pool
    # Keep independent witnesses of location and receiving velocity.
    target = np.where(floor[:, None], point, pos[other])
    return dict(
        ids=ids[good].tolist(), x=pos[ids][good].tolist(),
        before=v[ids][good].tolist(), after=end[ids][good].tolist(),
        receiver=np.where(floor, -1, other)[good].tolist(),
        target=target[good].tolist(),
        vz=np.where(floor, 0., v[other, 2])[good].tolist(),
        load=np.where(floor, load, 0.)[good].tolist(),
    )


class Arrivals:
    def __init__(self):
        self.spent = np.zeros(COUNT, dtype=bool)

    def __call__(self, frame):
        require(frame.mass_kg == MASS, "unexpected PBF mass")
        inside = frame.before.region.numpy() == 2
        count = int(np.count_nonzero(frame.after.region.numpy() == 2))
        rows = self._sample(frame, inside) if inside.any() else None
        return Batch(frame.start_s, frame.dt_s, (), dict(
            count=count, arrivals=rows,
        ))

    def _sample(self, frame, inside):
        v = frame.before.v_cm_s.numpy().astype(float)
        end = frame.after.v_cm_s.numpy().astype(float)
        if frame.start_s == 0.:
            self.spent |= inside & (v[:, 2] == 0.)
        slower = end[:, 2] - v[:, 2] > 5.
        loss = np.sum(v**2 - end**2, axis=1)
        valid = inside & ~self.spent & (v[:, 2] < -35.)
        ids = np.flatnonzero(valid & slower & (loss > 0.))
        if not len(ids):
            return None
        rows = _contacts(frame, inside, ids, v, end)
        self.spent[rows["ids"]] = True
        return rows


def _inside(points):
    z = points[:, 2]
    require(np.all((z >= .8) & (z < 11.8)), "jet outside mug")
    r = np.linalg.norm(points[:, :2], axis=1)
    require(all(d < radii(float(h), True)[0] for d, h in zip(r, z)),
            "jet outside mug")


def _validate(rows, cup):
    target = np.array(rows["target"])
    x = np.array(rows["x"])
    other = np.array(rows["receiver"])
    load = np.array(rows["load"])
    vz = np.array(rows["vz"])
    local = target - cup
    _inside(x - cup)
    _inside(local[other >= 0])
    floor = (
        (other == -1) & (vz == 0.) & (load > .0001)
        & (np.abs(local[:, 2] + load - .8 - SPACING / 2) < .00001)
        & (np.linalg.norm(local[:, :2], axis=1) < 3.)
    )
    pool = (
        (other >= 0) & (other < COUNT) & (other != rows["ids"])
        & (np.linalg.norm(x - target, axis=1) < H)
        & (target[:, 2] <= x[:, 2]) & (np.abs(vz) < 25) & (load == 0)
    )
    require(np.all(floor | pool), "invalid jet contact")
    return vz / 100


def _work(rows, cup):
    vz = _validate(rows, cup)
    v = np.array(rows["before"]) / 100
    end = np.array(rows["after"]) / 100
    loss = np.sum(v**2 - end**2, axis=1)
    approach = vz - v[:, 2]
    normal = approach**2 - (vz - end[:, 2])**2
    require(np.all(v[:, 2] < -.35), "invalid approach")
    require(np.all(end[:, 2] - v[:, 2] > .05), "missing slowdown")
    require(np.all(loss > 0), "no kinetic loss")
    work = .5 * MASS * np.maximum(0., np.minimum(loss, normal))
    return float(np.mean(approach**2)**.5), float(work.sum())


def reduce_jet(window):
    jet = window.get("jet")
    require(isinstance(jet, dict), "missing jet evidence")
    count = jet["count"]
    require(type(count) is int, "invalid occupancy")
    require(0 <= count <= COUNT, "invalid cup volume")
    dt = window["dt"]
    rows = jet["arrivals"]
    if rows is None:
        return dt, count * VOLUME, 0., 0., 0.
    ids = rows["ids"]
    require(len(ids) == len(set(ids)), "duplicate arrivals")
    require(all(type(i) is int for i in ids), "invalid jet identity")
    require(all(i in range(COUNT) for i in ids), "invalid jet identity")
    require(all(len(v) == len(ids) for v in rows.values()), "jet length")
    if not ids:
        return dt, count * VOLUME, 0., 0., 0.
    speed, work = _work(rows, window["cup"])
    return dt, count * VOLUME, len(ids) * VOLUME / dt, speed, work


class Ledger:
    """Enforce continuity and spatial registration of sparse jet evidence."""

    def __init__(self, model):
        self.model = model
        self.spent = set()
        self.count = None

    def consume(self, window):
        require(not window["tracks"], "duplicate jet transfer")
        inputs = reduce_jet(window)
        jet = window["jet"]
        delta = len(window["entries"]) - len(window["departures"])
        previous = jet["count"] - delta
        require(0 <= previous <= COUNT, "invalid previous fill")
        if self.count is not None:
            require(previous == self.count, "cup count mismatch")
        rows = jet["arrivals"]
        if rows and rows["ids"]:
            self._record(rows, previous)
        self.count = jet["count"]
        return inputs

    def _record(self, rows, previous):
        ids = rows["ids"]
        require(len(ids) <= previous, "insufficient particles")
        require(self.spent.isdisjoint(ids), "repeated jet work")
        offset = np.asarray(rows["x"]) / 100 - self.model.center_m
        distance = np.linalg.norm(offset, axis=1)
        require(np.all(distance <= self.model.radius_m),
                "outside response support")
        self.spent.update(ids)
