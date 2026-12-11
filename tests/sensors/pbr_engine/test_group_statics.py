"""Sustained-contact statics rejects every unmeasured load request."""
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


@pytest.mark.parametrize("points,weights", [
    ((_point(0.0, 0.0),), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),)),
    (_corners(), (BodyLoad(_WEIGHT, (0.06, 0.0, 0.0)),)),
    (_corners(), ()),
])
def test_unmeasured_statics_is_rejected_instead_of_solved(points, weights):
    with pytest.raises(GroupStaticsError, match="require measured"):
        solve_statics(points, weights)


def test_boundary_load_cannot_replace_measured_evidence():
    load = AppliedLoad((0.0, 0.0, -_WEIGHT), (0.06, 0.0, 0.0))
    with pytest.raises(GroupStaticsError, match="require measured"):
        solve_statics(_corners(), (), (load,))


def test_friction_cannot_enable_an_unmeasured_solution():
    load = AppliedLoad((8.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(GroupStaticsError, match="require measured"):
        solve_statics(_corners(), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),),
                      (load,), friction=0.5)


def test_a_group_with_no_contact_is_rejected():
    with pytest.raises(GroupStaticsError, match="at least one contact"):
        solve_statics((), (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))


def test_one_port_pair_binds_once():
    with pytest.raises(GroupStaticsError, match="once"):
        solve_statics((_point(0.0, 0.0), _point(0.0, 0.0)),
                      (BodyLoad(_WEIGHT, (0.0, 0.0, 0.0)),))


def test_four_symmetric_contacts_derive_the_legacy_heave_stiffness():
    profile = ContactProfile(_WEIGHT / 4.0, _RADIUS_M,
                              effective_modulus_pa=_MODULUS_PA)
    loads = [_contact_stiffness(profile, None, None) for _ in range(4)]
    hertz = 4.0 / 3.0 * _MODULUS_PA * (_RADIUS_M ** 0.5)
    legacy = 4.0 * 1.5 * hertz ** (2.0 / 3.0) * (_WEIGHT / 4.0) ** (1.0 / 3.0)
    assert sum(loads) == pytest.approx(legacy, rel=1.0e-12)
