"""Bind a loaded Newton pair to a persistent A04 material chart."""

from copy import copy
from dataclasses import dataclass
from math import cos, pi, sin, sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    Accuracy, ContactField, Law, Panel, Path, Target,
)
from .audio_publication import require


def _shape(scene, shape):
    name = scene["shape_label"][shape].split("/")[-1]
    transform = scene["shape_transform"][shape]
    require(np.allclose(transform[3:], [0, 0, 0, 1]),
            f"rotated collider {name}")
    return name, transform[:3].astype(float), scene["shape_scale"][shape]


def _law(scene, pair, area):
    ids = list(pair)
    k = scene["shape_material_ke"][ids].astype(float)
    require(np.all(k > 0), "missing contact stiffness")
    normal = 1 / ((1 / k).sum() * area)
    friction = np.sqrt(np.prod(scene["shape_material_mu"][ids]))
    # Shear/Young ratio for isotropic material, estimated Poisson .30.
    return Law(normal, normal / 2.6, (friction, friction))


def _face(model, index, name):
    body = model.scene["shape_body"][index]
    faces = model.faces
    if body == faces["disc"].body:
        require(name == "foot", f"unsupported disc contact {name}")
        return faces["disc"]
    blade = {"col_handle": "handle", "col_left_tine": "left",
             "col_right_tine": "right", "col_heel": "heel"}
    require(body == faces["handle"].body, f"unsupported body for {name}")
    require(name in blade, f"unsupported tool surface {name}")
    return faces[blade[name]]


def _support(model, index, name, part):
    body = model.scene["shape_body"][index]
    require(body >= 0, "unbound support")
    pose = part.before.pose[body]
    require(np.allclose(pose[3:], [0, 0, 0, 1]), "inclined support")
    require(np.array_equal(pose, part.after.pose[body]), "moving support")
    for owner in ("source", "target"):
        if body == model.faces[owner].body:
            require(name == "Floor", f"unsupported dish contact {name}")
            return model.faces[owner], pose[:3]
    label = model.scene["body_label"][body]
    require(label.endswith("/SpatulaRestRack"), f"unsupported {label}")
    require(name in ("col_front", "col_rear"), f"unsupported rack {name}")
    return None, pose[:3]


def _box_bounds(pose, center, dims, top, base, support):
    xy = dims[:2].astype(float)
    if support is not None:
        return -xy[0], xy[0], -xy[1], xy[1]
    require(np.linalg.norm(pose[3:6]) < .01, "rack footprint rotated")
    offset = top[:2] - pose[:2] - center[:2]
    lo = np.maximum(-xy, offset - base[:2])
    hi = np.minimum(xy, offset + base[:2])
    require(np.all(lo < hi), "no common cradle footprint")
    return lo[0], hi[0], lo[1], hi[1]


def _bounds(name, pose, center, dims, top, base, support):
    if name == "foot":
        r = float(dims[0])
        return 0., r, 0., pi*r
    return _box_bounds(pose, center, dims, top, base, support)


def _area(bounds):
    a, b, c, d = bounds
    return (b-a)*(d-c)


def _extent(support, half):
    if support:
        return half[1], half[0]
    return half[2], None


def _coeff(x, y):
    return np.stack((x, y-x))


@dataclass(frozen=True)
class Location:
    local: np.ndarray
    moving: np.ndarray
    fixed: np.ndarray


class Patch:
    """Stationary support and material coordinates on the moving plate."""

    def __init__(self, model, part, pair):
        self.pair = pair
        a, b = pair
        name, center, dims = _shape(model.scene, a)
        base, at, half = _shape(model.scene, b)
        self.face = _face(model, a, name)
        self.support, self.origin = _support(model, b, base, part)
        self.top = self.origin + at
        height, self.radius = _extent(self.support, half)
        self.top[2] += height
        self.disk = name == "foot"
        center[2] -= dims[1 if self.disk else 2]
        self.center = center
        self.pose = part.before.pose[self.face.body]
        self.bounds = _bounds(name, self.pose, center, dims, self.top,
                              half, self.support)
        self.locations = {}
        self.law = _law(model.scene, pair, _area(self.bounds))
        gauges = self.face.traces
        if self.support:
            gauges = np.concatenate((gauges, self.support.traces))
        self.project = np.vstack(gauges)

    def _point(self, u, v):
        if self.disk:
            radius = self.bounds[1]
            r, angle = sqrt(u*radius), 2*v/radius
            return self.center + [r*cos(angle), r*sin(angle), 0.]
        return self.center + [u, v, 0.]

    def _location(self, u, v):
        local = self._point(u, v)
        moving = np.zeros((3, len(self.project)))
        weights = np.kron(self.face.weights(local), np.eye(3))
        moving[:, :weights.shape[1]] = weights
        fixed = np.zeros_like(moving)
        if self.support:
            orientation = Rotation.from_quat(self.pose[3:])
            x = self.pose[:3] + orientation.apply(local) - self.origin
            x[2] = self.top[2] - self.origin[2]
            support = np.kron(self.support.weights(x), np.eye(3))
            fixed[:, weights.shape[1]:] = support
        return Location(np.r_[1., local], moving, fixed)

    def location(self, u, v):
        if (u, v) not in self.locations:
            self.locations[u, v] = self._location(u, v)
        return self.locations[u, v]

    def check(self, xyz):
        if self.support:
            require(np.linalg.norm(xyz[:2]-self.top[:2]) <= self.radius,
                    "material chart crosses dish edge")


def _sample(patch, transforms, q, dq, u, v, reference):
    loc = patch.location(u, v)
    x, y = transforms
    a, b = loc.local @ x, loc.local @ y
    patch.check(a)
    patch.check(b)
    start = x[1:].T @ loc.moving
    end = y[1:].T @ loc.moving
    trace = (start+end)/2 - loc.fixed
    # Rotation of the trace contributes prescribed transport work.
    shift = (end-start)/2
    imposed = _coeff(a - patch.top - shift @ q,
                     b - patch.top + shift @ (q+dq))
    if reference is not None:
        imposed[0] += reference(loc)
    return Path(_coeff(a, b), trace, np.stack((q, dq)), imposed, np.eye(3))


@dataclass(frozen=True)
class Chart:
    patch: Patch
    field: ContactField
    stored: float = 0.
    reference: object = None

    def step(self, motion, span, times, q, dq):
        patch = self.patch
        q, dq = patch.project @ q, patch.project @ dq
        transforms = [motion.at(patch.face.body, t)[0] for t in span]

        def sample(u, v):
            return _sample(patch, transforms, q, dq, u, v, self.reference)

        panel = Panel(*times, patch.pair, patch.bounds, sample)
        field = copy(self.field)
        trial = field.trial((panel,))
        trial.commit()
        updated = Chart(patch, field, trial.result.closing_j, self.reference)
        return updated, trial.result


def _loaded(part):
    data = part.impulses
    active = np.any(data.linear != 0, axis=1)
    require(not np.any(data.couple), "independent couple needs spin trace")
    first = data.shape0[active]
    second = data.shape1[active]
    normal = data.normal[active]
    require(np.all(abs(normal[:, 2]) > .99), "nonplanar loaded contact")
    top = normal[:, 2] > 0
    return set(zip(np.where(top, second, first).tolist(),
                   np.where(top, first, second).tolist()))


def _retired(pairs, old):
    for pair, chart in old.items():
        if pair not in pairs:
            require(not chart.stored,
                    f"lost loaded material pair {pair}")


def charts(model, part, old):
    pairs = _loaded(part)
    _retired(pairs, old)
    result = {}
    for pair in sorted(pairs):
        result[pair] = old.get(pair) or _new(model, part, pair)
    return result


def _new(model, part, pair):
    patch = Patch(model, part, pair)
    field = ContactField(patch.law, Accuracy(energy_j=1e-9))
    return Chart(patch, field)


def measure(part, pair):
    from dataclasses import replace

    return Target.from_intervals((replace(part, start=0.),), *pair)
