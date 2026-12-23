"""Physical 3D port traction projected through assembled modal vectors.

A vector port exposes one normal and two tangent force channels. Its component
map B and the retained mass-normalized eigenvector block Phi give the modal
matrix Phi.T B: the same matrix drives generalized force and reads pickup,
which preserves reciprocity. Legacy scalar/quadrature columns are never
relabelled as tangential channels.
"""
from __future__ import annotations

import math

import numpy as np

from .model import ComponentModel, VectorPortMap
from .numeric import project, run
from .spec import PortSpec

_FRAME_TOLERANCE = 1.0e-10


class TractionError(ValueError):
    """A requested physical traction channel is not present or valid."""


def _readonly(value, name: str) -> np.ndarray:
    array = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(array)):
        raise TractionError(f"{name} must be finite")
    array.setflags(write=False)
    return array


def _axis(value, name: str) -> np.ndarray:
    axis = _readonly(value, name)
    if axis.shape != (3,):
        raise TractionError("Port channel axes must be three-vectors")
    length = float(np.linalg.norm(axis))
    if length <= 0.0:
        raise TractionError(f"{name} must be non-zero")
    return axis / length


def _tangent_axis(normal, direction) -> np.ndarray:
    tangent = direction - np.dot(direction, normal) * normal
    length = float(np.linalg.norm(tangent))
    if length <= _FRAME_TOLERANCE:
        raise TractionError("Port direction must not be parallel to normal")
    return tangent / length


def channel_frame(normal, direction) -> np.ndarray:
    """A right-handed local frame: normal, tangent_x, tangent_y columns."""
    normal = _axis(normal, "port normal")
    tangent = _tangent_axis(normal, _axis(direction, "port direction"))
    second = np.cross(normal, tangent)
    return _readonly(np.column_stack((normal, tangent, second)),
                     "port channel frame")


def _normal_channel(component: ComponentModel, port_id: str) -> np.ndarray:
    normal = component.port_maps.get(port_id)
    if normal is None or normal.shape[1] != 1:
        raise TractionError(
            f"Port {port_id!r} has no single physical normal channel"
        )
    return normal


def _channel_column(component: ComponentModel, port_id: str,
                    value) -> np.ndarray:
    column = _readonly(value, f"port {port_id!r} channel")
    if column.shape != (component.M.shape[0], 1):
        raise TractionError("Traction channels must be (n_coords, 1)")
    return column


def traction_channels(component: ComponentModel, port_id: str,
                      tangent_x, tangent_y, *, frame=None) -> VectorPortMap:
    """Combine a legacy normal column with explicit tangent maps."""
    columns = [_normal_channel(component, port_id), tangent_x, tangent_y]
    checked = [_channel_column(component, port_id, value)
               for value in columns]
    if frame is None:
        raise TractionError("Traction channels need an explicit 3D frame")
    return VectorPortMap(np.hstack(checked), frame)


def face_axis(normal) -> int:
    """The local x/y/z axis of an axis-aligned physical face normal."""
    axis = _axis(normal, "port normal")
    rounded = np.rint(axis)
    aligned = np.allclose(axis, rounded, rtol=0.0, atol=_FRAME_TOLERANCE)
    if not aligned or np.count_nonzero(rounded) != 1:
        raise TractionError("Rigid vector ports need an axis-aligned face")
    return int(np.argmax(np.abs(rounded)))


def oriented_normal_column(port: PortSpec, base_column,
                           include_bulk: bool = True) -> np.ndarray:
    """Orient the legacy normal rows along their physical face axis."""
    column = _readonly(base_column, "base normal column")
    axis = face_axis(port.normal)
    if not include_bulk:
        return np.zeros_like(column)
    return column * float(np.sign(port.normal[axis]))


def _rigid_geometry(dims, tilt_inertias) -> tuple:
    dimensions = np.asarray(dims[:2], dtype=float)
    inertias = np.asarray(tilt_inertias, dtype=float)
    if np.any(dimensions <= 0.0) or np.any(inertias <= 0.0):
        raise TractionError(
            "Rigid traction needs positive dimensions/inertia")
    return dimensions, inertias


def _rigid_mass(mass: float, twist_inertia: float) -> None:
    if mass <= 0.0 or twist_inertia <= 0.0:
        raise TractionError("Rigid traction needs positive mass/inertia")


def rigid_traction_columns(port: PortSpec, dims, mass: float,
                           tilt_inertias, twist_inertia: float) -> np.ndarray:
    """Six-DOF rigid B for an axis-aligned face, in port channel axes.

    Rows are heave/z, the two legacy slope tilts, tx, ty and twist. A force
    at local position r contributes translation F/sqrt(m) and moment
    r cross F through each rotation's existing mass normalization.
    """
    frame = channel_frame(port.normal, port.direction)
    face_axis(port.normal)
    position = _readonly(port.position, "port position")
    if position.shape != (3,):
        raise TractionError("Port position must be a three-vector")
    dimensions, inertias = _rigid_geometry(dims, tilt_inertias)
    _rigid_mass(mass, twist_inertia)
    moments = np.column_stack([np.cross(position, axis)
                               for axis in np.eye(3)])
    angular = _angular_columns(6, dimensions, inertias, twist_inertia)
    columns = angular @ moments
    inverse_mass = 1.0 / math.sqrt(mass)
    columns[0, 2] = columns[3, 0] = columns[4, 1] = inverse_mass
    return columns @ frame


def _angular_columns(size, dims, tilts, twist):
    angular = np.zeros((size, 3))
    angular[1, 1] = 2 / (dims[0] * math.sqrt(tilts[0]))
    angular[2, 0] = -2 / (dims[1] * math.sqrt(tilts[1]))
    angular[5, 2] = 1 / math.sqrt(twist)
    return angular


def rigid_vector_map(port, columns, dims, tilts, twist):
    """Pair the force map with unit couples in the same port axes."""
    frame = channel_frame(port.normal, port.direction)
    angular = _angular_columns(len(columns), dims, tilts, twist)
    return VectorPortMap(columns, frame, angular @ frame)


def rigid_tangent_columns(port: PortSpec, dims, tilt_inertias,
                          mass: float = 1.0,
                          twist_inertia: float | None = None) -> np.ndarray:
    """Tangential rows for both tilts and twist on any supported face."""
    if twist_inertia is None:
        dimensions = np.asarray(dims[:2], dtype=float)
        twist_inertia = mass * float(np.dot(dimensions, dimensions)) / 12.0
    columns = rigid_traction_columns(
        port, dims, mass, tilt_inertias, twist_inertia)
    return columns[[1, 2, 5], 1:]


def component_traction_map(component: ComponentModel,
                           port_id: str) -> np.ndarray:
    """The component B matrix for an explicitly declared vector port."""
    mapping = component.vector_port_maps.get(port_id)
    if mapping is None:
        raise TractionError(
            f"Port {port_id!r} exposes no tangential traction channels"
        )
    return mapping.columns


def modal_traction_map(component: ComponentModel, mode_vectors,
                       port_id: str, offset: int = 0) -> np.ndarray:
    """Project component B through its block of assembled eigenvectors."""
    vectors = _readonly(mode_vectors, "assembled mode vectors")
    columns = component_traction_map(component, port_id)
    size = component.M.shape[0]
    if vectors.ndim != 2 or offset < 0 or offset + size > vectors.shape[0]:
        raise TractionError("Mode vectors do not match component coordinates")
    block = vectors[offset:offset + size]
    return _readonly(project(block, columns), "modal traction map")


def assembled_vector_pickups(components, offsets,
                             vectors) -> tuple[dict, dict]:
    """Project vector B matrices and retain their physical channel frames."""
    vectors = _readonly(vectors, "assembled mode vectors")
    rows, frames = {}, {}
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        block = vectors[start:start + size]
        for port_id, mapping in component.vector_port_maps.items():
            ref = f"{component.element_id}.{port_id}"
            rows[ref] = _readonly(
                project(block, mapping.columns), "assembled traction map")
            frames[ref] = mapping.frame
    return rows, frames


def _check_rotation(data, saddle):
    if saddle and data[0] <= 0:
        raise TractionError("expected right-handed saddle")
    if not data[1]:
        raise TractionError("Traction rotation must be orthonormal")


def rotate_traction_map(modal_map, rotation, *, saddle=False) -> np.ndarray:
    """Express modal force columns in a rotated contact/group frame."""
    mapping = _readonly(modal_map, "modal traction map")
    rotation = _readonly(rotation, "traction rotation")
    if mapping.ndim != 2 or mapping.shape[1] != 3 or rotation.shape != (3, 3):
        raise TractionError("Traction rotation needs a modes-by-3 map")
    data = run(930, [_FRAME_TOLERANCE], mapping.size + 2, rotation, mapping)
    _check_rotation(data, saddle)
    rotated = data[2:].reshape(mapping.shape)
    return _readonly(rotated, "rotated modal traction map")


def _frozen_matrix(value) -> np.ndarray:
    array = _readonly(value, "assembled traction map")
    if array.ndim != 2 or array.shape[1] != 3:
        raise TractionError("Assembled traction maps must be modes-by-3")
    return array


def freeze_traction_arrays(vectors, frames) -> tuple[dict, dict]:
    """Copy assembled traction data into immutable numeric arrays."""
    if set(vectors) != set(frames):
        raise TractionError(
            "Traction maps and frames must name the same ports")
    matrices = {ref: _frozen_matrix(value) for ref, value in vectors.items()}
    directions = {ref: _readonly(value, "assembled traction frame")
                  for ref, value in frames.items()}
    return matrices, directions


def assembly_traction_map(compiled, ref: str) -> np.ndarray:
    """Read one assembled modes-by-3 traction matrix by port reference."""
    mapping = compiled.port_vectors.get(ref)
    if mapping is None:
        raise TractionError(
            f"Assembly port {ref!r} exposes no tangential traction channels"
        )
    return mapping


def assembly_traction_frame(compiled, ref: str) -> np.ndarray:
    """The physical normal/tangent directions of an assembled vector port."""
    frame = compiled.port_vector_frames.get(ref)
    if frame is None:
        raise TractionError(f"Assembly port {ref!r} states no vector frame")
    return frame


def traction_modal_drive(modal_map, force_n) -> np.ndarray:
    """Generalized modal force for a physical 3D force in the map's frame."""
    mapping = _readonly(modal_map, "modal traction map")
    force = _readonly(force_n, "physical port force")
    if mapping.ndim != 2 or mapping.shape[1] != 3 or force.shape != (3,):
        raise TractionError(
            "Modal traction needs a modes-by-3 map and 3D force")
    return _readonly(mapping @ force, "modal traction drive")
