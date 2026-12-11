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


def _preload(point, load, tangent=(0.0, 0.0), reverse=False, *,
             normal=(0.0, 0.0, -1.0), torque=(0.0, 0.0, 0.0)):
    impulse = (tangent[0] * _DURATION, tangent[1] * _DURATION,
               -load * _DURATION)
    torque_impulse = tuple(item * _DURATION for item in torque)
    pair = (point.port_a, point.port_b)
    if reverse:
        pair = pair[::-1]
        impulse = tuple(-item for item in impulse)
        torque_impulse = tuple(-item for item in torque_impulse)
        normal = tuple(-item for item in normal)
    return MeasuredContactPreload(
        *pair, point.position_m, normal, impulse, torque_impulse,
        _DURATION, 0.0, _DURATION)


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
    assert solution.force_residual_n[2] == pytest.approx(-5.0)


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


def test_full_wrench_probe_reports_contact_and_applied_moments():
    point = _point(0.0, 0.0, 0)
    measured = (_preload(point, 10.0, torque=(1.0, 2.0, 3.0)),)
    load = AppliedLoad((10.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (0.0, 0.0, 0.0)),), (load,),
        measured=measured)
    assert solution.force_residual_n == pytest.approx((-10.0, 0.0, 0.0))
    assert solution.moment_residual_nm == pytest.approx((1.0, 2.0, 13.0))


def test_eccentric_horizontal_load_contributes_its_full_moment():
    point = _point(0.0, 0.0, 0)
    measured = (_preload(point, 10.0, (10.0, 0.0)),)
    load = AppliedLoad((10.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (0.0, 0.0, 0.0)),), (load,),
        measured=measured)
    assert solution.force_residual_n == pytest.approx((0.0, 0.0, 0.0))
    assert solution.moment_residual_nm == pytest.approx((0.0, 0.0, 10.0))


def test_contact_force_moment_arm_is_about_the_group_origin():
    point = ContactPoint("bench.p0", "A.p0", (1.0, 2.0, 3.0))
    measured = (_preload(
        point, 10.0, (4.0, 5.0), torque=(1.0, 2.0, 3.0)),)
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (0.0, 0.0, 0.0)),), measured=measured)
    assert solution.force_residual_n == pytest.approx((4.0, 5.0, 0.0))
    assert solution.moment_residual_nm == pytest.approx((-34.0, 24.0, 0.0))


def test_tilted_normal_uses_three_dimensional_tangential_load():
    point = _point(0.0, 0.0, 0)
    normal = (2.0 ** -0.5, 0.0, -2.0 ** -0.5)
    measured = (_preload(point, 10.0, normal=normal),)
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (0.0, 0.0, 0.0)),),
        friction=0.8, measured=measured)
    assert solution.contacts[0].load_n == pytest.approx(10.0 * 2.0 ** -0.5)
    assert solution.force_residual_n == pytest.approx((0.0, 0.0, 0.0))
    assert solution.slip


def test_reversed_pair_preserves_the_complete_contact_wrench():
    point = _point(0.0, 0.0, 0)
    weights = (BodyLoad(10.0, (0.0, 0.0, 0.0)),)
    forward = _preload(point, 10.0, (1.0, 2.0), torque=(1.0, 2.0, 3.0))
    reverse = _preload(
        point, 10.0, (1.0, 2.0), reverse=True, torque=(1.0, 2.0, 3.0))
    first = solve_statics((point,), weights, measured=(forward,))
    second = solve_statics((point,), weights, measured=(reverse,))
    assert second.force_residual_n == pytest.approx(first.force_residual_n)
    assert second.moment_residual_nm == pytest.approx(first.moment_residual_nm)
    assert second.moment_residual_nm == pytest.approx((1.0, 2.0, 3.0))


def test_eccentric_body_weight_contributes_its_full_moment():
    point = _point(0.0, 0.0, 0)
    measured = (_preload(point, 10.0),)
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (1.0, 0.0, 0.0)),), measured=measured)
    assert solution.force_residual_n == pytest.approx((0.0, 0.0, 0.0))
    assert solution.moment_residual_nm == pytest.approx((0.0, -10.0, 0.0))


def test_eccentric_vertical_load_contributes_its_full_moment():
    point = _point(0.0, 0.0, 0)
    measured = (_preload(point, 10.0),)
    load = AppliedLoad((0.0, 0.0, -2.0), (1.0, 0.0, 0.0))
    solution = solve_statics(
        (point,), (BodyLoad(10.0, (0.0, 0.0, 0.0)),), (load,),
        measured=measured)
    assert solution.force_residual_n == pytest.approx((0.0, 0.0, 2.0))
    assert solution.moment_residual_nm == pytest.approx((0.0, -2.0, 0.0))


@pytest.mark.parametrize("normal,tangents,mu", [
    (1.0, (2.0, -1.9), 0.5),
    (50.0, (30.0, -30.0), 0.04),
])
def test_opposite_contact_tangents_cannot_hide_sliding(normal, tangents, mu):
    points = (_point(0.0, 0.0, 0), _point(1.0, 0.0, 1))
    measured = tuple(
        _preload(point, normal, (tangent, 0.0))
        for point, tangent in zip(points, tangents)
    )
    solution = solve_statics(
        points, (BodyLoad(2.0*normal, (0.0, 0.0, 0.0)),),
        friction=mu, measured=measured)
    assert solution.slip
    assert all(row.sliding for row in solution.friction)
    assert all(row.margin_n < 0.0 for row in solution.friction)


def test_friction_equality_is_not_sliding():
    point = _point(0.0, 0.0, 0)
    measured = (_preload(point, 1.0, (0.5, 0.0)),)
    solution = solve_statics(
        (point,), (BodyLoad(1.0, (0.0, 0.0, 0.0)),),
        friction=0.5, measured=measured)
    assert not solution.slip
    assert solution.friction[0].margin_n == pytest.approx(0.0)


def _horizontal_preload():
    duration = _DURATION
    return MeasuredContactPreload(
        "bench.p0", "A.p0", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (10.0*duration, 0.0, 0.0), (0.0, 0.0, 0.0),
        duration, 0.0, duration,
    )


def test_horizontal_hold_with_zero_net_vertical_load_is_evaluated():
    point = _point(0.0, 0.0, 0)
    weights = (BodyLoad(10.0, (0.0, 0.0, 0.0)),)
    upward = AppliedLoad((0.0, 0.0, 10.0), (0.0, 0.0, 0.0))
    solution = solve_statics(
        (point,), weights, (upward,), measured=(_horizontal_preload(),))
    assert solution.residual_evaluated
    assert solution.force_residual_n == pytest.approx((10.0, 0.0, 0.0))
    assert solution.moment_residual_nm == pytest.approx((0.0, 0.0, 0.0))
    horizontal = AppliedLoad((10.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    balanced = solve_statics(
        (point,), weights, (upward, horizontal),
        measured=(_horizontal_preload(),))
    assert balanced.force_residual_n == pytest.approx((0.0, 0.0, 0.0))
    assert balanced.moment_residual_nm == pytest.approx((0.0, 0.0, 0.0))
