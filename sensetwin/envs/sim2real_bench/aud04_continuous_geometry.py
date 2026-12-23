"""World-space material paths and reciprocal A04 structural traces."""

from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.audio.pbr_engine.physics.graph.air_coupling import (
    Sheets, Structure,
)
from .aud04_assets import BLADE_Z_OFFSET
from .audio_publication import require


def _identity(scene, name):
    matches = [i for i, label in enumerate(scene["body_label"])
               if label.endswith("/" + name)]
    require(len(matches) == 1, f"missing or ambiguous {name}")
    return matches[0]


def _geometry(scene):
    tool = _identity(scene, "ThinSteelSpatula")
    neck = Rotation.from_euler("y", pi / 2).as_matrix()
    eye = np.eye(3)
    blade = BLADE_Z_OFFSET + .00023
    # Plate origins and local axes follow the asset's component frames.
    yield "handle", tool, (0., 0., 0.), eye
    yield "tang", tool, (.071, 0., 0.), eye
    yield "neck", tool, (.098, 0., -.0225), neck
    yield "heel", tool, (.104, 0., blade), eye
    yield "left", tool, (.127, .024, blade), eye
    yield "right", tool, (.127, -.024, blade), eye
    disc = _identity(scene, "BeechThinPatty")
    yield "disc", disc, (0., 0., .0041), eye
    floor = (0., 0., .0025)
    yield "source", _identity(scene, "Aud04SourcePlate"), floor, eye
    yield "target", _identity(scene, "Aud04TargetPlate"), floor, eye


def _component_trace(assembly, basis, ref):
    dynamic = assembly.port_vectors[ref]
    rigid = assembly.free_motion.port_vectors[ref]
    local = basis @ np.vstack((dynamic, rigid))
    return assembly.port_vector_frames[ref] @ local.T


def _areas(element, count):
    a, b, _ = element.dims_m
    if element.planform == "circular":
        # Voronoi radial strips centered at r/R = 0, 1/3, 2/3, 1.
        bands = np.diff(np.square([0., 1/6, .5, 5/6, 1.]))
        shares = np.r_[bands[0], np.repeat(bands[1:] / 8, 8)]
        return pi * a**2 * shares
    return np.full(count, a * b / count)


class Face:
    def __init__(self, assembly, basis, element, placement):
        self.body, self.center, self.rotation = placement
        gauges = [p for p in element.ports if p.id.startswith("face")]
        refs = [element.id + "." + p.id for p in gauges]
        traces = [_component_trace(assembly, basis, r) for r in refs]
        points = np.array([p.position for p in gauges])
        self.points = self.center + points @ self.rotation.T
        self.traces = self.rotation @ np.array(traces)
        self.normal = self.rotation[:, 2]
        self.areas = _areas(element, len(gauges))
        self.rows = self.normal @ self.traces
        self.xy = points[:, :2]
        self.width = np.array(gauges[0].cell_m)

    def weights(self, local):
        """Affine-complete moving least squares on measured gauges."""
        delta = ((local - self.center) @ self.rotation)[:2] - self.xy
        xy = delta / self.width
        a = np.column_stack((np.ones(len(xy)), xy))
        weights = (1 + np.sum(xy**2, axis=1))**-2
        left = a.T * weights
        return np.linalg.solve(left @ a, left)[0]


class Model:
    def __init__(self, scene, assembly):
        self.scene = scene
        ref = assembly.reference
        basis = ref.motion_modes
        prescribed = [_prescribed(*entry) for entry in ref.owners]
        require(sum(prescribed) == 18, "missing Newton carrier motion")
        self.solid = Structure(ref, prescribed)
        placement = {name: data for name, *data in _geometry(scene)}
        self.faces = {e.id: Face(assembly, basis, e, placement[e.id])
                      for e in assembly.spec.elements}


def _prescribed(owner, label):
    if owner in ("source", "target"):
        return label in ("plate_tx", "plate_ty", "plate_twist")
    if owner not in ("handle", "disc"):
        return False
    return label in ("plate_heave", "plate_tilt_x", "plate_tilt_y",
                     "plate_tx", "plate_ty", "plate_twist")


def _endpoint(motion, body, com):
    pose, twist = motion.pose[body], motion.twist[body]
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    spin = np.cross(twist[3:], rotation.T).T
    origin = twist[:3] - spin @ com
    return np.vstack((pose[:3], rotation.T)), np.vstack((origin, spin.T))


class Motion:
    """Cubic Hermite reconstruction of every material point."""

    def __init__(self, model, part):
        self.faces = model.faces
        for name in ("source", "target"):
            _stationary(part, self.faces[name].body)
        self.paths = {}
        self.dt = part.dt
        for face in self.faces.values():
            body = face.body
            com = model.scene["body_com"][body]
            p, v = _endpoint(part.before, body, com)
            q, w = _endpoint(part.after, body, com)
            self.paths[body] = (p, v * part.dt, q, w * part.dt)

    def at(self, body, t):
        p, v, q, w = self.paths[body]
        d = q - p
        a, b = 3*d - 2*v - w, v + w - 2*d
        pos = p + t*(v + t*(a + t*b))
        speed = (v + t*(2*a + 3*t*b)) / self.dt
        return pos, speed

    def _sample(self, face, t, q):
        m, v = self.at(face.body, t)
        displacement = np.einsum("ijk,k->ij", face.traces, q)
        local = face.points + displacement
        xyz = m[0] + local @ m[1:]
        n = face.normal @ m[1:]
        n /= np.linalg.norm(n)
        normals = np.broadcast_to(n, xyz.shape)
        speed = (v[0] + local @ v[1:]) @ n
        return xyz, normals, face.areas, n @ m[1:].T @ face.traces, speed

    def sheets(self, time, q):
        parts = (self._sample(face, time, q) for face in self.faces.values())
        return Sheets(*map(np.concatenate, zip(*parts)))


def _stationary(part, body):
    # Prescribed dish reactions have zero power only on a fixed bench.
    a, b = part.before, part.after
    require(np.array_equal(a.pose[body], b.pose[body]), "moving dish")
    require(not np.any([a.twist[body], b.twist[body]]), "moving dish")
