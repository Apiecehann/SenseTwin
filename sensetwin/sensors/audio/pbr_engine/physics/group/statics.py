"""Static pre-solve: the load a group's contacts carry before its modes.

A contact's tangent stiffness follows from the load it carries, so the loads
have to be known before the eigensolve. The pre-solve closes the group's free
body under the members' weights and the declared boundary loads; the contact
reactions are the unknowns. It never reads a collision impulse: an impulse is
tens of times the weight and would raise the stiffness severalfold.

The normal loads come from one rigid settling plane over the contact points,
which is what equal contact stiffness means. One contact point, a symmetric
set and an eccentric load all fall out of the same three equations, so the
pre-solve needs no case table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

_LOAD_TOLERANCE = 1.0e-12


class GroupStaticsError(ValueError):
    """A group whose contacts cannot carry its own load."""


class BodyLoad(NamedTuple):
    """One member's weight and the point it acts at, in the group frame."""

    weight_n: float
    position_m: tuple[float, float, float]


class AppliedLoad(NamedTuple):
    """A declared force and the point it acts at, in the group frame.

    This is what an authored boundary load becomes once its port has been
    placed: the record keeps the port, the pre-solve works on geometry.
    """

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
    """The normal load one contact carries, and whether it can carry it.

    A contact that would have to pull reports the load the solve wanted and
    ``supporting`` false, so nothing downstream can mistake it for a pre-load.
    """

    point: ContactPoint
    load_n: float
    supporting: bool


@dataclass(frozen=True)
class StaticSolution:
    """The contacts' loads, balance residuals and whether they slide."""

    contacts: tuple[ContactLoad, ...]
    total_load_n: float
    slip: bool
    force_residual_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    moment_residual_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    measured: bool = False
    residual_evaluated: bool = True


def solve_statics(contacts, weights, applied=(), *,
                  friction: float = 0.0,
                  measured=()) -> StaticSolution:
    """Use measured pre-loads when supplied, otherwise solve compression."""
    points = _checked_points(contacts)
    friction = _checked_friction(friction)
    total_n, centre_m = _pressure(weights, applied)
    if measured:
        from .measured import solve_measured
        return solve_measured(
            points, measured, total_n, centre_m, applied, friction)
    kept, loads = _settle(points, total_n, centre_m)
    return StaticSolution(
        _rows(points, kept, loads), total_n,
        _slides(applied, total_n, friction),
    )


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


def _checked_friction(friction: float) -> float:
    if not math.isfinite(friction) or friction < 0.0:
        raise GroupStaticsError("Contact friction must be finite and positive")
    return float(friction)


def _pressure(weights, applied) -> tuple[float, np.ndarray]:
    """The downward load and the point it acts through."""
    total, moment = _weight_pressure(weights)
    extra, extra_moment = _applied_pressure(applied)
    total -= extra
    moment -= extra_moment
    if total <= 0.0:
        raise GroupStaticsError(
            "A group needs a downward load before its contacts carry it"
        )
    return total, moment / total


def _weight_pressure(weights) -> tuple[float, np.ndarray]:
    total = 0.0
    moment = np.zeros(2)
    for body in weights:
        _checked_weight(body)
        total += body.weight_n
        moment += body.weight_n * _horizontal(body.position_m, "body weight")
    return total, moment


def _checked_weight(body) -> None:
    if not math.isfinite(body.weight_n) or body.weight_n <= 0.0:
        raise GroupStaticsError("A body weight must be finite and positive")


def _applied_pressure(applied) -> tuple[float, np.ndarray]:
    """The upward share of the declared loads and the moment it applies."""
    upward = 0.0
    moment = np.zeros(2)
    for item in applied:
        force = _vector(item.force_n, "applied load force")
        upward += force[2]
        moment += force[2] * _horizontal(item.position_m, "applied load")
    return upward, moment


def _horizontal(vector, where: str) -> np.ndarray:
    values = np.array(_vector(vector, where), dtype=float)
    return values[:2]


def _vector(vector, where: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in vector)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise GroupStaticsError(f"A {where} needs three finite numbers")
    return values[0], values[1], values[2]


def _settle(points, total_n: float, centre_m: np.ndarray):
    """Drop pulling contacts, with at most one removal per remaining point."""
    kept = list(points)
    tolerance = _LOAD_TOLERANCE * total_n
    while kept:
        loads = _plane(kept, total_n, centre_m)
        if np.all(loads >= -tolerance):
            clamped = np.where(np.abs(loads) <= tolerance, 0.0, loads)
            return kept, _positive_loads(kept, clamped, total_n, centre_m)
        kept.pop(int(np.argmin(loads)))
    raise GroupStaticsError(
        "No contact can carry the group's load in compression"
    )


def _positive_loads(points, loads, total_n, centre_m):
    """Refine active preloads without clamped zero contacts."""
    active = loads > 0.0
    if np.all(active):
        return loads
    kept = [point for point, keep in zip(points, active) if keep]
    loads[active] = _plane(kept, total_n, centre_m)
    return loads


def _plane(points, total_n: float, centre_m: np.ndarray) -> np.ndarray:
    """Direct least-squares force and moment equilibrium in the group frame."""
    design = np.array([_row(point) for point in points]).T
    demand = np.array([total_n, *(total_n * centre_m)])
    loads = np.linalg.lstsq(design, demand, rcond=None)[0]
    _checked_equilibrium(design, demand, loads, total_n, centre_m)
    return loads


def _row(point: ContactPoint) -> tuple[float, ...]:
    """One contact's force and moments per unit normal load."""
    return (1.0, point.position_m[0], point.position_m[1])


def _checked_equilibrium(design, demand, loads, total_n, centre_m) -> None:
    """Reject unsupported demands with load-scaled force/moment limits."""
    residual = design @ loads - demand
    radius = np.max(np.hypot(design[1], design[2]))
    moment_scale = total_n * max(radius, np.linalg.norm(centre_m))
    scales = np.array([total_n, moment_scale, moment_scale])
    finite = np.all(np.isfinite(residual))
    if not finite or np.any(np.abs(residual) > _LOAD_TOLERANCE * scales):
        raise GroupStaticsError(
            "Contacts cannot balance the group's force and moment"
        )


def _rows(points, kept, loads) -> tuple[ContactLoad, ...]:
    by_point = {id(point): (point, load) for point, load in zip(kept, loads)}
    rows = []
    for point in points:
        share = by_point.get(id(point))
        load = 0.0 if share is None else float(share[1])
        rows.append(ContactLoad(point, load, load > 0.0))
    return tuple(rows)


def _slides(applied, total_n: float, friction: float) -> bool:
    """Whether the declared horizontal load outruns the friction budget."""
    horizontal = np.zeros(2)
    for item in applied:
        horizontal += np.array(item.force_n[:2], dtype=float)
    return bool(np.hypot(*horizontal) > friction * total_n)
