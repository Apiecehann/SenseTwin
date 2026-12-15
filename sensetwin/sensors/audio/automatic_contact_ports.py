"""Read authored acoustic support ports into the capture group frame."""
from __future__ import annotations

from .automatic_contact_geometry import Port, unit
from .automatic_contact_model import AutomaticContactPolicy
from .pbr_engine.core.cache import ByteLRU
from .newton_contact import GroupFrame


def authored_ports(objects, policy: AutomaticContactPolicy):
    """Read explicit support ports; automatic mode has no line/ring path."""
    frame = policy.group_frame or GroupFrame()
    ports = []
    for member in objects:
        for ref in member.spec.support_ports:
            element_id, _, port_id = ref.rpartition(".")
            element = _element(member, element_id)
            port = _port(element, port_id)
            ports.append(_port_record(member, ref, port, frame))
    return tuple(ports)


def _port_record(member, ref, port, frame):
    if port.kind not in ("point", "area"):
        raise ValueError("automatic line/ring support mapping unsupported")
    position = frame.point(member.pose.apply(port.position))
    normal = frame.vector(member.pose.apply_normal(port.normal))
    radius = None if port.radius_m is None else float(port.radius_m)
    return Port(f"{member.id}.{ref}", member.id, position, unit(normal),
                radius, port.position, unit(port.normal))


def pose_source(batch, poses):
    """Prefer solved-contact poses, then fill summary-only member poses."""
    evidence = batch.pair_summaries or batch.pair_impact_runs
    if poses is not None or not evidence:
        return batch.contact_body_poses if poses is None else poses
    contact = batch.contact_body_poses
    seen = {pose.body_id for pose in contact}
    return contact + tuple(pose for pose in batch.event_body_poses
                           if pose.body_id not in seen)

class AutomaticContactPortContext:
    """Cache authored ports and placements by exact member pose per apply."""
    def __init__(self, objects, policy: AutomaticContactPolicy):
        self.authored = authored_ports(objects, policy)
        self._placed = ByteLRU(max_entries=256)
    def placed(self, batch, registry, frame, poses=None, *, members=None):
        selected = pose_source(batch, poses)
        key = (id(registry), _frame_key(frame), _member_key(members),
               tuple(sorted(_pose_key(pose) for pose in selected)))
        placed = self._placed.get(key)
        if placed is None:
            from .automatic_contact_mapping import placed_ports
            placed = placed_ports(
                self.authored, batch, registry, frame, selected,
                members=members)
            self._placed.put(key, placed)
        return placed

    @property
    def byte_stats(self):
        return self._placed.byte_stats
def _member_key(members):
    return None if members is None else tuple(sorted(members))
def _frame_key(frame):
    rotation = frame.world_to_group_rotation
    rows = None if rotation is None else tuple(tuple(row) for row in rotation)
    return tuple(frame.origin_world_m), rows
def _pose_key(pose):
    return (pose.body_id, tuple(pose.position_world_m),
            tuple(pose.quaternion_world_xyzw))


def _element(member, element_id):
    for element in member.spec.elements:
        if element.id == element_id:
            return element
    raise ValueError(f"Unknown support element {element_id!r}")


def _port(element, port_id):
    for port in element.ports:
        if port.id == port_id:
            return port
    raise ValueError(f"Unknown support port {port_id!r}")
