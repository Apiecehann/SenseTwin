"""The contact dimension and the two rotational coefficients it gates, against the stub builder.

``deps.newton_contact_dimension``'s cases: the dimension lives in a sparse custom-attribute dict while the two
coefficients live in parallel lists, an off-by-one in either is fatal rather than tolerated, and the two read-backs
report what the finalized model and the solver's MuJoCo model actually carry. Moved verbatim out of
``tests/deps/test_newton_contact.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import deps
from deps.newton_contact import (
    CONDIM_ATTRIBUTE,
    CONTACT_CONDIM,
    bind_contact_dimensions,
    contact_dimension_callback,
    contact_dimensions,
    solver_contact_dimensions,
)

from _newton_contact_scene import (
    BOX,
    COLLIDE_SHAPES,
    HYDROELASTIC,
    _Array,
    _Builder,
    _Model,
    _scene,
    installed,
)


# --------------------------------------------------------------------------- the contact dimension


def test_the_dimension_goes_into_the_sparse_dict_add_shape_leaves_empty(installed):
    """``condim`` is a ``SHAPE``-frequency custom attribute, so its overrides are a dict keyed by **shape index**.

    Not a parallel list like the two coefficients below, and the difference is the whole trap: ``add_shape`` only
    allocates the dict when a shape passes ``custom_attributes``, and this scene passes none — so the attribute exists
    with ``values is None`` and an in-place write into it raises ``TypeError``. Newton's own Panda example creates the
    dict for the same reason, and a version of this callback that skipped it would fail at scene build rather than
    silently, which is the good case.
    """
    builder = installed(_scene())
    attribute = builder.custom_attributes[CONDIM_ATTRIBUTE]
    assert attribute.values is None, "add_shape with no custom_attributes leaves no override storage"

    contact_dimension_callback(("cup_yellow",))()

    assert attribute.values == {1: CONTACT_CONDIM}, "only the object's shape index, and only that one"


def test_the_pads_keep_mujocos_default_and_only_the_objects_are_widened(installed):
    """The task hands this callback the objects alone, because Newton resolves a pair's dimension as a **maximum**.

    So flagging the objects fixes every contact a rotation can happen in — object-pad, object-table, object-object —
    while the pads and the arm stay at 3. Each extra dimension is an extra constraint row against a fixed ``njmax``,
    and the row budget is shared with the hydroelastic manifold, so widening the pads would buy nothing and cost rows.
    """
    builder = installed(_scene())
    contact_dimension_callback(("cup_yellow",))()

    assert builder.custom_attributes[CONDIM_ATTRIBUTE].values == {1: CONTACT_CONDIM}
    assert 2 not in builder.custom_attributes[CONDIM_ATTRIBUTE].values, "shape 2 is the finger hull and was not asked for"


def test_both_rotational_coefficients_are_written_in_place(installed):
    """The coefficients are parallel **lists**, one entry per shape, and the model is built from the builder's own.

    Rebuilding the list instead of mutating it writes to a copy and leaves the builder's array untouched, which shows up
    as a scene that was widened to ``condim=6`` and still resists nothing — the inert-coefficient failure this module
    documents, reached from the other side.
    """
    builder = installed(_scene())
    before = list(builder.shape_material_mu_torsional)
    contact_dimension_callback(("cup_yellow",), condim=6, mu_torsional=0.02, mu_rolling=0.003)()

    assert builder.shape_material_mu_torsional[1] == pytest.approx(0.02)
    assert builder.shape_material_mu_rolling[1] == pytest.approx(0.003)
    assert builder.shape_material_mu_torsional[0] == before[0], "the palm was not asked for and must not move"
    assert builder.shape_material_mu_rolling[2] == pytest.approx(0.0001), "nor the finger hull"


def test_a_builder_without_the_condim_attribute_is_fatal(installed):
    """A scene that cannot be addressed must fail loudly: the alternative is a grasp that merely resists nothing.

    ``mjc:condim`` is registered by ``SolverMuJoCo.register_custom_attributes``, and the USD import path requires the
    caller to have done it. A missing attribute means the value has nowhere to go, and *not* an error the solver would
    ever raise: every shape would simply build at MuJoCo's default of 3.
    """
    builder = installed(_Builder(
        bodies=["object"],
        shape_body=[0],
        shape_flags=[COLLIDE_SHAPES],
        shape_type=[BOX],
        custom_attributes={},
    ))
    with pytest.raises(RuntimeError, match="register_custom_attributes"):
        contact_dimension_callback(("object",))()


def test_a_coefficient_list_that_does_not_match_the_shape_count_is_fatal(installed):
    """Same guard as the stiffness list, for the same reason: an off-by-one writes a pad's value onto a neighbour."""
    builder = _scene()
    builder.shape_material_mu_rolling = builder.shape_material_mu_rolling[:-1]
    installed(builder)
    with pytest.raises(RuntimeError, match="shape_material_mu_rolling entries"):
        contact_dimension_callback(("cup_yellow",))()


def test_a_dimension_mujoco_does_not_define_is_refused(installed):
    """MuJoCo's contact dimension is a *shape* of friction cone — 1, 3, 4 or 6 — not a count.

    Two and five do not exist, and neither the solver nor the constraint allocator rejects them: the result is a contact
    that resists in a direction the model does not describe, which is exactly the class of silent error this module
    exists to make loud.
    """
    installed(_scene())
    for condim in (0, 2, 5, 7):
        with pytest.raises(ValueError, match="not one of MuJoCo's"):
            contact_dimension_callback(("cup_yellow",), condim=condim)()
def test_contact_dimensions_reads_the_finalized_model(monkeypatch):
    """The read-back that turns "the scene asked for six" into "the solver was given six"."""
    model = _Model(condim=np.array([3, 6, 6, 3], dtype=np.int32))
    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: model))
    np.testing.assert_array_equal(contact_dimensions(), [3, 6, 6, 3])


def test_contact_dimensions_refuses_a_model_without_the_attribute(monkeypatch):
    """Absent and defaulted are different answers, and conflating them is how a widening goes missing.

    ``tools/diag_friction.py``'s first condim column substituted MuJoCo's default of 3 whenever the attribute was
    missing, so it would have reported "condim = 3 on every shape" — a correct-looking reading — for a model where the
    attribute was not there at all and no write could ever have taken effect.
    """
    model = _Model(condim=None)
    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: model))
    with pytest.raises(RuntimeError, match="no mujoco:condim attribute"):
        contact_dimensions()


def test_solver_contact_dimensions_resolves_each_shape_through_the_solvers_own_mapping(monkeypatch):
    """One step further out than the model read-back: what MuJoCo's geoms were actually built with.

    Shapes and geoms are not one-to-one — this scene's 59 shapes collapse to 15 geoms, because every visual mesh
    produces none — so the read is resolved through the solver's own ``newton_shape_to_mjc_geom`` and unmapped shapes
    come back as ``-1`` rather than as a value belonging to a neighbour.
    """

    class _Solver:
        """The two attributes the read-back touches."""

        class mjw_model:
            """The MuJoCo model, with a 2-D array as ``mujoco_warp`` allocates it."""

            geom_condim = _Array(np.array([[3, 6, 6]], dtype=np.int32))

        newton_shape_to_mjc_geom = _Array(np.array([0, 1, -1, 2, 9], dtype=np.int32))

    monkeypatch.setattr(deps.NewtonManager, "_solver", _Solver(), raising=False)
    np.testing.assert_array_equal(solver_contact_dimensions(), [3, 6, -1, 6, -1])


def test_solver_contact_dimensions_refuses_a_scene_off_the_mujoco_path(monkeypatch):
    """A group name and a solver name are different answers, and the second is the one that matters."""
    monkeypatch.setattr(deps.NewtonManager, "_solver", None, raising=False)
    with pytest.raises(RuntimeError, match="not running the MuJoCo solver"):
        solver_contact_dimensions()


def test_bind_contact_dimensions_fires_once_and_removes_itself(installed):
    """One-shot for the same reason the hydroelastic binder is: callbacks live on the physics *class*.

    A permanent registration would apply the first environment's dimension — and its raised rolling coefficient — to
    every later one, including the ones measuring the baseline it is being compared against.
    """
    manager = deps.NewtonManager
    installed(_scene())
    before = len(manager._callbacks)
    handle = bind_contact_dimensions(("cup_yellow",))
    try:
        assert len(manager._callbacks) == before + 1
        manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
        assert handle.id not in manager._callbacks, "the callback must not survive its own event"
    finally:
        manager.deregister_callback(handle)

    later = installed(_scene())
    manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
    assert later.custom_attributes[CONDIM_ATTRIBUTE].values is None, "a later scene must not inherit the dimension"


def test_the_two_binders_are_independent(installed):
    """A point contact has a dimension too, so the two switches are registered separately and neither implies the other.

    This is what makes a ``condim`` sweep possible on the hydroelastic scene *and* on the point-contact baseline, which
    is the only way to tell an effect of the contact dimension from an effect of the contact model.
    """
    builder = installed(_scene())
    contact_dimension_callback(("cup_yellow",))()
    assert builder.custom_attributes[CONDIM_ATTRIBUTE].values == {1: CONTACT_CONDIM}
    assert not builder.shape_flags[1] & HYDROELASTIC, "widening a contact does not make it hydroelastic"
