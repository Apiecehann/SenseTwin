"""The contact stiffness and damping, against the stub builder.

``deps.newton_contact_stiffness``'s cases: two parallel lists mutated in place rather than rebuilt, a list that
does not match the shape count refused, a non-positive stiffness and a negative damping refused, and the binder
firing once and removing itself. Moved verbatim out of ``tests/deps/test_newton_contact.py``.
"""

from __future__ import annotations

import pytest

import deps
from deps.newton_contact import (
    bind_contact_stiffness,
    contact_stiffness_callback,
)

from _newton_contact_scene import _scene, installed


def test_the_contact_stiffness_is_written_in_place_on_the_selected_shapes(installed):
    """Two more parallel lists, one entry per shape, mutated rather than rebuilt.

    The same trap the two friction coefficients have: rebuilding a list writes to a copy, so the builder's own array
    keeps Newton's default and the scene reports a stiffness it does not have.
    """
    builder = installed(_scene())
    before = list(builder.shape_material_ke)
    contact_stiffness_callback(("cup_yellow",), ke=25000.0, kd=120.0)()

    assert builder.shape_material_ke[1] == pytest.approx(25000.0)
    assert builder.shape_material_kd[1] == pytest.approx(120.0)
    assert builder.shape_material_ke[0] == before[0], "the palm was not asked for and must not move"
    assert builder.shape_material_ke[2] == pytest.approx(2500.0), "nor the finger hull"
    assert builder.shape_material_kd[2] == pytest.approx(100.0)


def test_a_stiffness_list_that_does_not_match_the_shape_count_is_fatal(installed):
    """An off-by-one writes the value onto a neighbouring shape, which reads as "stiffening changed nothing"."""
    builder = _scene()
    builder.shape_material_ke = builder.shape_material_ke[:-1]
    installed(builder)
    with pytest.raises(RuntimeError, match="shape_material_ke entries"):
        contact_stiffness_callback(("cup_yellow",))()


def test_a_non_positive_stiffness_and_a_negative_damping_are_refused(installed):
    """Zero stiffness is a contact that never pushes back; negative damping is an energy source in the solver.

    Both are reachable from a config file, and neither is rejected by the solver: it simply integrates them.
    """
    installed(_scene())
    with pytest.raises(ValueError, match="positive stiffness"):
        contact_stiffness_callback(("cup_yellow",), ke=0.0)()
    with pytest.raises(ValueError, match="non-negative damping"):
        contact_stiffness_callback(("cup_yellow",), kd=-1.0)()


def test_bind_contact_stiffness_fires_once_and_removes_itself(installed):
    """One-shot for the same reason the other two binders are: callbacks live on the physics *class*.

    A permanent registration would apply the first environment's stiffness to every later one, including the ones
    measuring the default it is being compared against.
    """
    manager = deps.NewtonManager
    installed(_scene())
    before = len(manager._callbacks)
    handle = bind_contact_stiffness(("cup_yellow",), ke=25000.0)
    try:
        assert len(manager._callbacks) == before + 1
        manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
        assert handle.id not in manager._callbacks, "the callback must not survive its own event"
    finally:
        manager.deregister_callback(handle)

    later = installed(_scene())
    manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
    assert later.shape_material_ke[1] == pytest.approx(2500.0), "a later scene must not inherit the stiffness"
