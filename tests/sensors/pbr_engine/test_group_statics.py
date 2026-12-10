"""The load a group's contacts carry, before any mode is solved."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_linear import (
    _contact_stiffness,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_profile import (
    ContactProfile,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    AppliedLoad,
    BodyLoad,
    ContactPoint,
    GroupStaticsError,
    solve_statics,
)

_WEIGHT = 1.2 * 9.81
_RADIUS_M = 0.005
_MODULUS_PA = 1.0e9


def _point(x, y, port="p0"):
    return ContactPoint(f"body.{port}", f"bench.{port}", (x, y, 0.0))


def _corners():
    return tuple(
        ContactPoint(f"body.p{index}", f"bench.p{index}", (x, y, 0.0))
        for index, (x, y) in enumerate(
            ((-0.1, -0.1), (-0.1, 0.1), (0.1, -0.1), (0.1, 0.1)))
    )


def _record_lstsq(monkeypatch):
    shapes = []
    original = np.linalg.lstsq

    def recorded(design, demand, **kwargs):
        shapes.append(design.shape)
        return original(design, demand, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", recorded)
    return shapes


def test_one_contact_carries_the_whole_weight():
    solution = solve_statics((_point(0.0, 0.0),),
                             (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))
    assert solution.total_load_n == pytest.approx(_WEIGHT)
    assert solution.contacts[0].load_n == pytest.approx(_WEIGHT)
    assert solution.contacts[0].supporting
    assert not solution.slip


def test_symmetric_contacts_split_the_weight_evenly():
    solution = solve_statics(_corners(),
                             (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))
    loads = [contact.load_n for contact in solution.contacts]
    assert loads == pytest.approx([_WEIGHT / 4.0] * 4)


def test_the_corner_nearer_the_load_carries_more():
    load = BodyLoad(_WEIGHT, (0.06, 0.0, 0.0))
    solution = solve_statics(_corners(), (load,))
    near = solution.contacts[2].load_n + solution.contacts[3].load_n
    far = solution.contacts[0].load_n + solution.contacts[1].load_n
    assert near > far
    assert near + far == pytest.approx(_WEIGHT)


def test_two_contacts_split_by_the_lever_rule():
    contacts = (_point(-0.1, 0.0, "left"), _point(0.1, 0.0, "right"))
    solution = solve_statics(contacts, (BodyLoad(_WEIGHT, (0.05, 0.0, 0.0)),))
    left, right = solution.contacts
    assert left.load_n == pytest.approx(_WEIGHT * 0.25)
    assert right.load_n == pytest.approx(_WEIGHT * 0.75)


def test_a_contact_that_would_pull_is_dropped_and_reported():
    heavy = BodyLoad(_WEIGHT, (0.09, 0.09, 0.0))
    solution = solve_statics(_corners(), (heavy,))
    loads = [contact.load_n for contact in solution.contacts]
    expected = np.array([0.0, 0.05, 0.05, 0.9]) * _WEIGHT
    assert loads == pytest.approx(expected)
    assert [contact.supporting for contact in solution.contacts] == [
        False, True, True, True,
    ]


def test_a_load_outside_the_support_hull_is_rejected(monkeypatch):
    shapes = _record_lstsq(monkeypatch)
    heavy = BodyLoad(_WEIGHT, (0.30, 0.0, 0.0))
    with pytest.raises(GroupStaticsError, match="force and moment"):
        solve_statics(_corners(), (heavy,))
    assert len(shapes) <= len(_corners()) + 1


def test_direct_least_squares_uses_the_force_moment_matrix(monkeypatch):
    shapes = _record_lstsq(monkeypatch)
    solve_statics(_corners(), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))
    assert shapes[0] == (3, 4)
    assert all(shape[0] == 3 for shape in shapes)


def test_rank_deficient_collinear_supports_carry_a_compatible_load():
    contacts = tuple(_point(x, 0.0, str(index))
                     for index, x in enumerate((0.0, 0.1, 0.2)))
    solution = solve_statics(contacts,
                             (BodyLoad(_WEIGHT, (0.1, 0.0, 0.0)),))
    assert [contact.load_n for contact in solution.contacts] == pytest.approx(
        [_WEIGHT / 3.0] * 3)


@pytest.mark.parametrize("weight", [1.0e-9, 1.0e9])
def test_impossible_supports_fail_with_load_scaled_residuals(weight):
    with pytest.raises(GroupStaticsError, match="force and moment"):
        solve_statics((_point(0.0, 0.0),),
                      (BodyLoad(weight, (0.1, 0.0, 0.0)),))


def test_one_ulp_past_a_corner_has_identical_preloads():
    weight = BodyLoad(_WEIGHT, (0.1, 0.0, 0.0))
    shifted = BodyLoad(_WEIGHT, (np.nextafter(0.1, np.inf), 0.0, 0.0))
    edge = solve_statics(_corners(), (weight,))
    beyond = solve_statics(_corners(), (shifted,))
    assert [contact.load_n for contact in edge.contacts] == [
        contact.load_n for contact in beyond.contacts
    ]


def test_a_declared_load_shares_the_pressure_centre():
    load = AppliedLoad((0.0, 0.0, -_WEIGHT), (0.06, 0.0, 0.0))
    solution = solve_statics(_corners(), (), (load,))
    near = solution.contacts[2].load_n + solution.contacts[3].load_n
    assert near > _WEIGHT / 2.0
    assert solution.total_load_n == pytest.approx(_WEIGHT)


def test_an_upward_load_that_outlifts_the_group_is_rejected():
    load = AppliedLoad((0.0, 0.0, _WEIGHT * 2.0), (0.0, 0.0, 0.0))
    with pytest.raises(GroupStaticsError):
        solve_statics(_corners(), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
                      (load,))


def test_a_group_with_no_contact_is_rejected():
    with pytest.raises(GroupStaticsError):
        solve_statics((), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))


def test_one_port_pair_binds_once():
    with pytest.raises(GroupStaticsError):
        solve_statics((_point(0.0, 0.0), _point(0.0, 0.0)),
                      (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))


def test_a_horizontal_load_inside_the_friction_budget_does_not_slide():
    grip = AppliedLoad((2.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    solution = solve_statics(_corners(),
                             (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
                             (grip,), friction=0.5)
    assert not solution.slip


def test_a_horizontal_load_past_the_friction_budget_slides():
    grip = AppliedLoad((8.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    solution = solve_statics(_corners(),
                             (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
                             (grip,), friction=0.5)
    assert solution.slip


def test_four_symmetric_contacts_derive_the_legacy_heave_stiffness():
    profile = ContactProfile(_WEIGHT / 4.0, _RADIUS_M,
                             effective_modulus_pa=_MODULUS_PA)
    loads = [_contact_stiffness(profile, None, None) for _ in range(4)]
    hertz = 4.0 / 3.0 * _MODULUS_PA * (_RADIUS_M ** 0.5)
    legacy = 4.0 * 1.5 * hertz ** (2.0 / 3.0) * (_WEIGHT / 4.0) ** (1.0 / 3.0)
    assert sum(loads) == pytest.approx(legacy, rel=1.0e-12)
