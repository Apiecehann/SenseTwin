"""Resolve measured slipping-contact tangent coefficients for a port pair."""
from __future__ import annotations

from collections.abc import Mapping

from .model import GroupObjectError, validate_tangential


def _coefficient_pair(value):
    if isinstance(value, (int, float)):
        return value, value
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise GroupObjectError(
            "A tangential contact needs (stiffness, damping)")
    return value


def _pair(value):
    if value is None or value == ():
        return 0.0, 0.0
    stiffness, damping = _coefficient_pair(value)
    validate_tangential(stiffness, damping, "contact")
    return float(stiffness), float(damping)


def _consistent(mapping, forward, reverse):
    value = mapping[forward]
    if reverse not in mapping:
        return value
    if mapping[reverse] != value:
        raise GroupObjectError("A contact pair states conflicting tangents")
    return value


def _mapped(mapping, port_a: str, port_b: str):
    forward = (port_a, port_b)
    if forward in mapping:
        return _consistent(mapping, forward, (port_b, port_a))
    return mapping.get((port_b, port_a), ())


def contact_tangential(specification, port_a: str, port_b: str):
    """Read a pair mapping, reversed pair, or one scalar/(k,c) default."""
    if isinstance(specification, Mapping):
        specification = _mapped(specification, port_a, port_b)
    return _pair(specification)
