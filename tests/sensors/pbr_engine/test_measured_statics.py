"""Measured pre-loads bypass analytic redistribution and expose residuals."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    AppliedLoad,
    BodyLoad,
    ContactPoint,
    GroupStaticsError,
    solve_statics,
)

_DURATION = 0.001
_WEIGHT = 120.0


def _point(x, y, index):
    return ContactPoint(f"bench.p{index}", f"A.p{index}", (x, y, 0.0))


def _corners():
    return tuple(
        _point(x, y, index)
        for index, (x, y) in enumerate((
            (-0.1, -0.1), (-0.1, 0.1), (0.1, -0.1), (0.1, 0.1)))
    )


def _preload(point, load, tangent=(0.0, 0.0), reverse=False):
    impulse = (tangent[0] * _DURATION, tangent[1] * _DURATION,
               -load * _DURATION)
    pair = (point.port_a, point.port_b)
    normal = (0.0, 0.0, -1.0)
    if reverse:
        pair = pair[::-1]
        impulse = tuple(-item for item in impulse)
        normal = tuple(-item for item in normal)
    return MeasuredContactPreload(
        *pair, point.position_m, normal, impulse,
        (0.0, 0.0, 0.0), _DURATION, 0.0, _DURATION)


def test_eccentric_measured_loads_are_used_verbatim():
    points = _corners()
    measured = tuple(_preload(point, load) for point, load in zip(
        points, (10.0, 20.0, 40.0, 50.0)))
    solution = solve_statics(
        points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),), measured=measured)
    assert [row.load_n for row in solution.contacts] == pytest.approx(
        [10.0, 20.0, 40.0, 50.0])
    assert solution.measured
    assert solution.force_residual_n == pytest.approx((0.0, 0.0, 0.0))


def test_an_extra_downward_load_becomes_a_force_residual():
    points = _corners()
    measured = tuple(_preload(point, load) for point, load in zip(
        points, (11.25, 21.25, 41.25, 51.25)))
    solution = solve_statics(
        points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),), measured=measured)
    assert solution.total_load_n == pytest.approx(125.0)
    assert solution.force_residual_n[2] == pytest.approx(5.0)


def test_measured_tangential_load_can_exceed_friction():
    points = _corners()
    measured = tuple(_preload(point, 30.0, (2.0, 0.0)) for point in points)
    solution = solve_statics(
        points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
        friction=0.05, measured=measured)
    assert solution.slip
    assert solution.force_residual_n[0] == pytest.approx(8.0)


def test_reversed_port_orientation_keeps_action_reaction_consistent():
    points = _corners()
    measured = tuple(_preload(point, 30.0, reverse=True) for point in points)
    solution = solve_statics(
        points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),), measured=measured)
    assert [row.load_n for row in solution.contacts] == pytest.approx(
        [30.0] * 4)


def test_partial_measured_coverage_is_rejected():
    points = _corners()
    with pytest.raises(GroupStaticsError, match="cover every"):
        solve_statics(
            points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
            measured=(_preload(points[0], 30.0),))


def test_duplicate_measured_pairs_are_rejected():
    points = _corners()
    measured = tuple(_preload(point, 30.0) for point in points)
    with pytest.raises(GroupStaticsError, match="duplicate"):
        solve_statics(
            points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
            measured=measured + (measured[0],))


def test_non_positive_measured_compression_is_rejected():
    points = _corners()
    measured = tuple(_preload(point, 30.0) for point in points)
    measured = (_preload(points[0], -1.0),) + measured[1:]
    with pytest.raises(GroupStaticsError, match="positive compression"):
        solve_statics(
            points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
            measured=measured)


def test_declared_horizontal_load_is_part_of_the_residual():
    points = _corners()
    measured = tuple(_preload(point, 30.0, (1.0, 0.0)) for point in points)
    load = AppliedLoad((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    solution = solve_statics(
        points, (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),), (load,),
        friction=0.5, measured=measured)
    assert solution.force_residual_n[0] == pytest.approx(3.0)
