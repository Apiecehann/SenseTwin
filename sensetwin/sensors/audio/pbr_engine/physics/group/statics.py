"""Measured static pre-resolution for sustained contact groups.

A sustained contact's tangent stiffness follows from its measured normal load.
Complete Newton-derived evidence is mandatory: this module validates the group
vocabulary and delegates to the measured wrapper, but never synthesizes or
redistributes contact reactions from member weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from .friction import ContactFrictionDiagnostic, checked_friction


class GroupStaticsError(ValueError):
    """A group whose contacts cannot carry its own load."""


class BodyLoad(NamedTuple):
    """One member's weight and the point it acts at, in the group frame."""

    weight_n: float
    position_m: tuple[float, float, float]


class AppliedLoad(NamedTuple):
    """A declared force and the point it acts at, in the group frame."""

    force_n: tuple[float, float, float]
    position_m: tuple[float, float, float]


@dataclass(frozen=True)
class ContactPoint:
    """One bindable place, in the group frame."""

    port_a: str
    port_b: str
    position_m: tuple[float, float, float]


@dataclass(frozen=True)
class ContactLoad:
    """The measured normal load one contact carries."""

    point: ContactPoint
    load_n: float
    supporting: bool


@dataclass(frozen=True)
class StaticSolution:
    """Measured contact loads, balance residuals and sliding diagnostics."""

    contacts: tuple[ContactLoad, ...]
    total_load_n: float
    slip: bool
    force_residual_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    moment_residual_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    measured: bool = True
    residual_evaluated: bool = True
    friction: tuple[ContactFrictionDiagnostic, ...] = ()


def solve_statics(contacts, weights, applied=(), *,
                  friction: float = 0.0,
                  measured=()) -> StaticSolution:
    """Use complete measured pre-loads; reject every unmeasured group."""
    points = _checked_points(contacts)
    friction = checked_friction(friction)
    _checked_weights(weights)
    _checked_applied(applied)
    if not measured:
        raise GroupStaticsError(
            "Sustained contacts require measured pre-load evidence")
    from .measured import solve_measured

    return solve_measured(points, measured, weights, applied, friction)


def _checked_points(contacts) -> tuple[ContactPoint, ...]:
    points = tuple(contacts)
    if not points:
        raise GroupStaticsError("A group needs at least one contact")
    _checked_unique(points)
    for point in points:
        _checked_pair(point)
    return points


def _checked_unique(points) -> None:
    pairs = [(point.port_a, point.port_b) for point in points]
    if len(set(pairs)) != len(pairs):
        raise GroupStaticsError("A group binds each port pair once")


def _checked_pair(point: ContactPoint) -> None:
    if not point.port_a or not point.port_b:
        raise GroupStaticsError("A contact point needs both ports")
    _vector(point.position_m, "contact position")


def _checked_weights(weights) -> None:
    for body in weights:
        if not math.isfinite(body.weight_n) or body.weight_n <= 0.0:
            raise GroupStaticsError("A body weight must be finite and positive")
        _vector(body.position_m, "body weight position")


def _checked_applied(applied) -> None:
    for item in applied:
        _vector(item.force_n, "applied load force")
        _vector(item.position_m, "applied load position")


def _vector(vector, where: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in vector)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise GroupStaticsError(f"A {where} needs three finite numbers")
    return values[0], values[1], values[2]
