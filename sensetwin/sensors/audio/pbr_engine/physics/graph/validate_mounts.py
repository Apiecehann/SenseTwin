"""Validate prescribed anchor geometry and selected constraint channels."""

import numpy as np

from ..string_mesh import array, require
from .pose import port_group_normal
from .traction import channel_frame
from .validate_common import is_unit_vector
from .validate_junctions import validate_junction


_TRANSLATION = frozenset(("normal", "tangent_x", "tangent_y"))
_ROTATION = frozenset("rotation_" + axis for axis in _TRANSLATION)


def _anchor(anchor):
    array(anchor.position_m, (3,))
    require(is_unit_vector(anchor.normal), "expected unit anchor normal")
    channel_frame(anchor.normal, anchor.direction)
    return anchor


def _channels(mount, vector):
    channels = set(mount.channels)
    require(channels, "empty mount")
    require(len(channels) == len(mount.channels), "duplicate channel")
    require(channels <= _TRANSLATION | _ROTATION, "unknown mount channel")
    if not vector:
        require(channels == {"normal"}, "expected scalar normal mount")
    if mount.edge.kind == "spring":
        require(channels <= _TRANSLATION, "spring needs translation")
    array(mount.offsets or (0.,) * len(channels), (len(channels),))


def _endpoints(edge, anchors, ports):
    require(edge.kind in {"glue", "spring"}, "expected glue or spring")
    require(len(edge.ports) == 2, "mount needs two ports")
    ref, fixed = edge.ports
    require(ref in ports, "unknown structural port")
    require(fixed in anchors, "unknown prescribed anchor")
    port = ports[ref]
    require(port.kind not in {"volume", "frame_line"},
            "expected mechanical mount")
    validate_junction(edge, {ref: port.kind, fixed: "point"})
    normal = port_group_normal(port)
    require(np.isclose(abs(np.dot(normal, anchors[fixed].normal)),
                       1., atol=1e-12, rtol=0),
            "incompatible anchor normal")
    return ref


def _reserve(mount, ref, occupied):
    if mount.edge.kind != "glue":
        return
    for channel in mount.channels:
        key = (ref, channel)
        require(key not in occupied, "conflicting restraint")
        occupied.add(key)


def validate_mounts(anchors, mounts, ports, vectors):
    for anchor in anchors.values():
        _anchor(anchor)
    occupied = set()
    for mount in mounts:
        ref = _endpoints(mount.edge, anchors, ports)
        require(ref in vectors, "expected mechanical owner")
        _channels(mount, vectors[ref])
        _reserve(mount, ref, occupied)
