"""The load a group's contacts carry, before any mode is solved."""
from __future__ import annotations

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
    heavy = BodyLoad(_WEIGHT, (0.30, 0.0, 0.0))
    solution = solve_statics(_corners(), (heavy,))
    dropped = [contact for contact in solution.contacts
               if not contact.supporting]
    assert dropped
    assert all(contact.load_n <= 0.0 for contact in dropped)
    carried = sum(contact.load_n for contact in solution.contacts
                  if contact.supporting)
    assert carried > 0.0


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
