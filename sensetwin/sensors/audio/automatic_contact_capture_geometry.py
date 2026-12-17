"""Capture and graph limits derived from compiled port coverage."""
from dataclasses import replace
import math


def geometry_policy(policy, ports):
    """Derive mapping/drift limits from nearest-port layout coverage."""
    if not policy.derive_geometry_limits:
        return policy
    spacing = _port_coverage(ports)
    if spacing is None:
        return policy
    geometric_radius = spacing / 2.0
    radius = spacing
    normal = min(policy.graph_normal_drift_deg, math.degrees(math.asin(
        geometric_radius / spacing)))
    rotation = min(policy.graph_rotation_drift_deg, math.degrees(
        math.atan2(geometric_radius, spacing)))
    position = min(policy.graph_position_drift_m or math.inf, spacing)
    return replace(
        policy, capture_radius_m=radius, graph_position_drift_m=position,
        graph_normal_drift_deg=normal, graph_rotation_drift_deg=rotation)


def _port_coverage(ports):
    """Return the largest member-nearest port spacing in the layout."""
    by_member = {}
    for port in ports:
        by_member.setdefault(port.member_id, []).append(port.local_position)
    coverage = [_member_coverage(positions)
                for positions in by_member.values()]
    nearest = [value for value in coverage if value is not None]
    return max(nearest) if nearest else None


def _member_coverage(positions):
    distances = []
    for index, position in enumerate(positions):
        distances.extend(_positive_distances(position, positions[index + 1:]))
    return min(distances, default=None)


def _positive_distances(position, others):
    return [distance for other in others
            if (distance := math.dist(position, other)) > 0]
