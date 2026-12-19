"""Resolve automatic point wrenches on a frozen vector assembly."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import fsum

import numpy as np

from ..core.point_binding import Lifecycle
from ..physics.graph.component_cache import build_component
from ..physics.graph.contact_patch import boundary_names
from ..physics.graph.pose import (
    port_group_direction, port_group_normal, port_group_position,
)
from ..physics.graph.spec import split_port_ref
from ..physics.graph.traction import (
    assembly_traction_frame, assembly_traction_map, channel_frame,
    rotate_traction_map,
)
from ..physics.posed_geometry import _rotate
from .plate_pickup import bending_basis, sampler
from .shared_work import Drive


def _member(port):
    return port.partition(".")[0]


def _checked_life(row):
    if row.sample_time_s != row.start_s:
        raise ValueError("misaligned source timestamp")
    return Lifecycle(row.world, row.source_id, row.segment_id,
                     row.start_s, row.end_s, row.occupied, row.power_w)


def original_rows(binding, rows):
    """Recover original ports before continuous resampling or localization."""
    rows = tuple(rows)
    result = {_checked_life(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("ambiguous original row")
    if set(result) != set(binding.rows):
        raise ValueError("missing or foreign original rows")
    return result


def _ports(point, row, registry):
    pairs = row.shape_pairs or ((row.shape0, row.shape1),)
    if point.interaction[1] not in {tuple(sorted(p)) for p in pairs}:
        raise ValueError("unmatched shape pair")
    ports = {_member(ref): ref for ref in (row.port_a, row.port_b)}
    members = tuple(registry.get(i) for i in point.shapes)
    if len(ports) != 2 or set(members) != ports.keys():
        raise ValueError("ambiguous shape to port mapping")
    return tuple(ports[name] for name in members)


@lru_cache(maxsize=64)
def _inertia(element, named):
    """Keep only the immutable records from the component build."""
    component = build_component(element, named)
    return component.modal_inertia, bending_basis(element, component)


def _metadata(compiled, element):
    named = boundary_names(compiled.spec)
    return _inertia(element, named.get(element.id, frozenset()))


def _angular_rows(compiled, element, index, metadata=None):
    """Rigid rotations dual to the tilt and twist in rigid_traction_columns."""
    inertia, _ = metadata or _metadata(compiled, element)
    rows = compiled.radiation_source.blocks[index]
    if not element.vector_traction or len(rows) != len(inertia):
        raise ValueError("missing rigid vector coordinates")
    if element.kind == "rod" or element.solid_basis == "sphere":
        return _rim_rotation(element, rows, inertia)
    x, y, yaw = _rotation_lengths(element)
    return np.column_stack((
        -2 * rows[2] / (y * np.sqrt(inertia[2].value)),
        2 * rows[1] / (x * np.sqrt(inertia[1].value)),
        rows[5] / (yaw * np.sqrt(inertia[5].value)),
    ))


def _rim_rotation(element, rows, inertia):
    radius = element.dims_m[0]
    if element.kind == "rod":
        radius = element.dims_m[1] / 2
    masses = np.array([v.value for v in inertia[3:6]])
    return rows[3:6].T / (radius * np.sqrt(masses))


def _rotation_lengths(element):
    x, y = element.dims_m[:2]
    if element.planform == "circular":
        return 2 * x, 2 * y, x
    return x, y, 1.


def _port(compiled, ref, motion=None):
    return _resolve(compiled, ref, motion)[0]


def _resolve(compiled, ref, motion):
    mapping = assembly_traction_map(compiled, ref)
    local = assembly_traction_frame(compiled, ref)
    name, port_id = split_port_ref(ref)
    elements = compiled.spec.elements
    index = next(i for i, e in enumerate(elements) if e.id == name)
    element = elements[index]
    port = next(p for p in element.ports if p.id == port_id)
    metadata = _metadata(compiled, element)
    angular = _angular_rows(compiled, element, index, metadata)
    origin, axes = _placement(motion, element, port)
    rotation = axes @ local.T
    base = (origin, rotate_traction_map(mapping, axes),
            rotate_traction_map(angular, rotation))
    rows = compiled.radiation_source.blocks[index]
    sample = _sampler(element, port, rows, metadata, axes, rotation)
    return base, sample


def _sampler(element, port, rows, metadata, axes, rotation):
    if element.kind == "rod":
        from ..physics.graph.rod_vector import rod_sampler
        return rod_sampler(element, port, rows, rotation)
    if element.solid_basis == "sphere":
        from ..physics.graph.sphere_vector import sphere_sampler
        return sphere_sampler(element, port, rows, rotation, metadata[0])
    return sampler(element, port, rows, metadata, axes, rotation)


def _placement(motion, element, port):
    if motion is None:
        axes = channel_frame(port_group_normal(port),
                             port_group_direction(port))
        return port_group_position(port), axes
    pose = np.asarray(motion.sources[element.id][0])
    rotation = _rotate(np.eye(3), pose[3:]).T
    offset = np.subtract(port.position, element.face_position)
    origin = pose[:3] + rotation @ offset
    axes = rotation @ channel_frame(port.normal, port.direction)
    return origin, axes


def _rotation(frame):
    rotation = np.column_stack([frame.vector(axis) for axis in np.eye(3)])
    if not np.isclose(np.linalg.det(rotation), 1., rtol=0., atol=1e-10):
        raise ValueError("expected proper world rotation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0):
        raise ValueError("invalid world frame")
    return rotation


@dataclass(frozen=True)
class Projection:
    point: object
    position: np.ndarray
    normal: np.ndarray
    rotation: np.ndarray
    sides: tuple

    @property
    def event(self):
        return self.point.interaction

    def drives(self, wrench):
        force = self.rotation @ wrench[:3]
        torque = self.rotation @ wrench[3:]
        axial = self.normal[:, None] * (self.normal @ force)
        if self.point.status == "normal_only":
            axial = force
        for sign, (key, (origin, linear, angular)) in zip(
                (1., -1.), self.sides, strict=True):
            pickup = point_pickup(self.position, origin, linear, angular)
            friction = pickup @ (force - axial) + angular @ torque
            yield key, Drive(sign * (pickup @ axial), sign * friction)


def point_pickup(position, origin, linear, angular):
    moment = np.cross(np.asarray(position) - origin, np.eye(3)).T
    return linear + angular @ moment


def face_change(face, projections, loads, initial, terminal):
    """Signed sliding attribution shift on the measured displacement."""
    terms = []
    for point in face.solve.points:
        i = point.ordinal
        terms.extend(_shift(projections[i], loads[i], face.nominal_a_to_b,
                            initial, terminal))
    return fsum(terms)


def _shift(projection, wrench, axis, initial, terminal):
    normal = projection.rotation @ axis
    nominal = replace(projection, normal=normal / np.linalg.norm(normal))
    # Constant force. The unchanged free couple drops out exactly.
    force = wrench[:, :1].copy()
    force[3:] = 0.
    actual = projection.drives(force)
    other = nominal.drives(force)
    for (key, a), (_, b) in zip(actual, other, strict=True):
        dq = terminal[key][0] - initial[key][0]
        yield from a.friction[:, 0] * dq
        yield from -b.friction[:, 0] * dq


def _side(world, ref, banks, ports, motion, position=None):
    identity = world, _member(ref)
    if identity not in banks:
        raise ValueError("missing member bank")
    key, compiled = banks[identity]
    if (key, ref) not in ports:
        ports[key, ref] = _resolve(compiled, ref, motion)
    base, sample = ports[key, ref]
    return key, _located(base, sample, position)


def _located(base, sample, position):
    if sample is None or position is None:
        return base
    origin, linear, angular = base
    return origin, linear + sample(np.subtract(position, origin)), angular


def projection(point, data, row, scene, banks, ports):
    refs = _ports(point, row, scene.shape_members)
    return paired_projection(point, data, refs, scene, banks, ports)


def paired_projection(point, data, refs, scene, banks, ports):
    rotation = _rotation(scene.frame)
    normal = rotation @ data["normal_a_to_b"][point.ordinal]
    position = scene.frame.point(data["point_world_m"][point.ordinal])
    sides = []
    for ref in refs:
        sides.append(_side(point.world, ref, banks, ports, scene.motion,
                           position))
    return Projection(point, np.asarray(position),
                      normal / np.linalg.norm(normal), rotation, tuple(sides))
