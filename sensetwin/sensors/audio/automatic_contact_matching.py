"""Internal port compatibility scoring and nearest-match selection."""
from __future__ import annotations
import math
from .automatic_contact_geometry import dot


def _index_ports(ports):
    indexed = {}
    for port in ports:
        indexed.setdefault(port.member_id, []).append(port)
    return {member: tuple(members) for member, members in indexed.items()}


def _match_limits(policy):
    return (policy.capture_radius_m,
            math.cos(math.radians(policy.graph_normal_drift_deg)))


def _compatible_distance(port, midpoint, normal, limits):
    radius, minimum_dot = limits
    distance = math.dist(port.position, midpoint)
    if distance > radius or abs(dot(port.normal, normal)) < minimum_dot:
        return None
    return distance


def _compatible_ports(ports, midpoint, normal, limits):
    for port in ports:
        distance = _compatible_distance(port, midpoint, normal, limits)
        if distance is not None:
            yield port, distance


def _second_candidates(seconds, midpoint, normal, limits):
    if not seconds:
        return ((None, 0.0),)
    return tuple(_compatible_ports(seconds, midpoint, normal, limits))


def _scored_matches(firsts, seconds, midpoint, normal, limits):
    second_candidates = _second_candidates(seconds, midpoint, normal, limits)
    first_candidates = _compatible_ports(firsts, midpoint, normal, limits)
    for a, first_distance in first_candidates:
        for b, second_distance in second_candidates:
            yield (a, b), first_distance + second_distance


def _nearest_scored(scored, description, owner):
    selected, nearest, count = None, math.inf, 0
    for match, distance in scored:
        count += distance == nearest
        if distance < nearest:
            selected, nearest, count = match, distance, 1
    _match_count(count, description, owner)
    return selected


def _match_count(count, description, owner):
    if count == 0:
        raise ValueError(f"{owner} maps to 0 {description}")
    if count != 1:
        raise ValueError(f"{owner} maps to {count} {description} "
                         "at equal summed distance")


def _nearest_match(firsts, seconds, midpoint, normal, limits, description,
                   owner="contact"):
    scored = _scored_matches(firsts, seconds, midpoint, normal, limits)
    return _nearest_scored(scored, description, owner)


def _matches(firsts, seconds, midpoint, normal, policy):
    scored = _scored_matches(firsts, seconds, midpoint, normal,
                             _match_limits(policy))
    return tuple(match for match, _ in scored)


def _select_match(matches, midpoint, description, owner="contact"):
    scored = ((match, sum(math.dist(port.position, midpoint)
                          for port in match if port is not None))
              for match in matches)
    return _nearest_scored(scored, description, owner)
