"""Prescribed support traces and their conjugate anchor wrenches."""

from dataclasses import dataclass

import numpy as np

from ..string_mesh import require
from .numeric import accumulate, energy
from .pose import port_group_direction, port_group_normal, port_group_position
from .spec import split_port_ref
from .traction import channel_frame


@dataclass(frozen=True)
class SupportTrace:
    connection: str
    anchor: str
    rows: np.ndarray
    target: np.ndarray
    wrench: np.ndarray
    stiffness: float
    damping: float
    fixed: bool
    driven: bool


def _axes(anchor, channels):
    frame = channel_frame(anchor.normal, anchor.direction)
    names = ("normal", "tangent_x", "tangent_y")
    indices = [names.index(c.removeprefix("rotation_")) for c in channels]
    rotation = np.array([c.startswith("rotation_") for c in channels])
    return frame[:, indices], rotation


def _vector_rows(mapping, port, axes, rotation):
    basis = channel_frame(port_group_normal(port), port_group_direction(port))
    transform = basis.T @ axes
    columns = mapping.columns @ transform
    if rotation.any():
        require(mapping.angular is not None, "missing angular trace")
        columns[:, rotation] = mapping.angular @ transform[:, rotation]
    return columns.T


def _local_rows(component, port, axes, rotation):
    mapping = component.vector_port_maps.get(port.id)
    if mapping is not None:
        return _vector_rows(mapping, port, axes, rotation)
    sign = np.sign(np.dot(port_group_normal(port), axes[:, 0]))
    return sign * component.port_maps[port.id].T


def _arms(port, anchor, count):
    arm = np.subtract(port_group_position(port), anchor.position_m)
    if count == 1 or port.kind not in {"line", "ring"}:
        return arm
    from .element_plate import _line_points, _ring_points

    points = (_line_points(port) if port.kind == "line"
              else _ring_points(port, count))
    local = channel_frame(port.normal, port.direction)
    group = channel_frame(port_group_normal(port), port_group_direction(port))
    return arm + (points - port.position) @ local @ group.T


def _wrench(port, anchor, axes, rotation, count):
    forces = np.broadcast_to(axes * ~rotation, (3, count))
    moments = np.cross(_arms(port, anchor, count), forces.T).T
    return np.vstack((forces, moments + axes * rotation))


def _trace(context, mount, anchor, port):
    edge = mount.edge
    owner, _ = split_port_ref(edge.ports[0])
    axes, rotation = _axes(anchor, mount.channels)
    local = _local_rows(context.components[owner], port, axes, rotation)
    count, width = local.shape
    rows = np.zeros((count, context.size))
    start = context.offsets[owner]
    rows[:, start:start + width] = local
    target = np.broadcast_to(mount.offsets or (0.,), (count,)).copy()
    wrench = _wrench(port, anchor, axes, rotation, count)
    for array in (rows, target, wrench):
        array.setflags(write=False)
    return SupportTrace(edge.id, anchor.id, rows, target, wrench,
                        edge.stiffness_n_m or 0., edge.damping_ns_m or 0.,
                        edge.kind == "glue",
                        edge.ports[1].startswith("PrescribedMotion."))


def add_mounts(graph, context, junction):
    fixed, mounts = graph.supports()
    anchors = graph.anchors(fixed)
    ports = graph.ports
    for mount in mounts:
        ref, name = mount.edge.ports
        trace = _trace(context, mount, anchors[name], ports[ref])
        junction.supports.append(trace)
        if trace.fixed:
            junction.rows.append(trace.rows)
        else:
            block = energy(trace.rows.T, trace.stiffness, trace.damping)
            accumulate(junction, block)
