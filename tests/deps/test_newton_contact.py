"""The hydroelastic contact model's shape selection, against a stub builder.

Hydroelastic contact is switched on by a flag with no configuration seam: it lives on Newton's ``ModelBuilder``, one
entry per shape, and it is applied by a ``MODEL_INIT`` callback between the scene being loaded and the model being
finalized. That puts the whole feature in a place where a mistake is *silent in a specific and expensive way*:

* selecting the wrong shapes gives a contact model applied to part of the grasp, which reads downstream as "the grasp
  still fails" rather than as "the selection was wrong";
* selecting the *right* shapes but not giving them an SDF gives a hydroelastic flag with no hydroelastic contact —
  ``finalize`` falls back to an empty SDF and the pair then produces **no contact at all**, which is indistinguishable
  from "the pads never reached the object";
* cooking the SDF once per shape instead of once per mesh turns a two-cook build into an 8192-cook one at 4096
  environments.

None of those needs a GPU to test, and none of them is detectable from the outside. So the callback is a function of a
builder object and nothing else, and these tests hand it fakes: what is under test is *which* shapes it picks and
*what* it writes to them.

The cases are split by subject: this file holds the hydroelastic flag itself — the callback, its binder and the
read-back of the finalized model — ``test_newton_contact_shapes.py`` the selection all three switches share,
``test_newton_contact_dimension.py`` the contact dimension and its two rotational coefficients,
``test_newton_contact_stiffness.py`` the contact stiffness and damping, and ``test_newton_contact_wiring.py``
what the task asks for.
"""

from __future__ import annotations

import numpy as np

import pytest

import deps
from deps.newton_contact import (
    HYDROELASTIC_KH,
    HYDROELASTIC_MAX_RESOLUTION,
    HYDROELASTIC_NARROW_BAND,
    bind_hydroelastic,
    hydroelastic_callback,
    hydroelastic_shape_indices,
)

from _newton_contact_scene import (
    BOX,
    COLLIDE_SHAPES,
    CONVEX_MESH,
    HYDROELASTIC,
    MESH,
    _Builder,
    _Mesh,
    _Model,
    _scene,
    installed,
)


# --------------------------------------------------------------------------- application


def test_a_primitive_gets_a_generated_sdf_and_no_mesh_cook(installed):
    """``finalize`` generates a primitive's SDF from the flag, so the callback must only set its parameters."""
    builder = installed(_scene())
    hydroelastic_callback(("cup_yellow",), device="cpu")()

    assert builder.shape_flags[1] & HYDROELASTIC
    assert builder.shape_sdf_max_resolution[1] == HYDROELASTIC_MAX_RESOLUTION
    assert tuple(builder.shape_sdf_narrow_band_range[1]) == HYDROELASTIC_NARROW_BAND
    assert builder.shape_type[1] == BOX, "a primitive keeps its type; only the SDF parameters changed"
    assert builder.shape_material_kh[1] == HYDROELASTIC_KH


def test_a_hull_gets_a_mesh_sdf_and_is_retyped_to_mesh(installed):
    """Newton generates no SDF for a ``CONVEX_MESH``, and a hydroelastic shape without one produces no contact.

    ``finalize`` only picks up an existing SDF from the ``MESH`` branch, so the retype is what makes the cook reach the
    model. Both halves are asserted because either alone leaves the pair silently contactless.
    """
    builder = installed(_scene())
    hull = builder.shape_source[2]
    hydroelastic_callback(("panda_leftfinger",), device="cpu")()

    assert builder.shape_flags[2] & HYDROELASTIC
    assert builder.shape_type[2] == MESH
    assert len(hull.cooks) == 1
    assert hull.cooks[0]["max_resolution"] == HYDROELASTIC_MAX_RESOLUTION
    assert tuple(hull.cooks[0]["narrow_band_range"]) == HYDROELASTIC_NARROW_BAND
    assert hull.cooks[0]["margin"] == pytest.approx(0.01), "the SDF band must start where the pipeline's gap does"
    assert hull.cooks[0]["device"] == "cpu"


def test_one_source_mesh_is_baked_and_cooked_once_for_every_shape_that_shares_it(installed):
    """A replicated scene shares one hull between every world's copy of a finger.

    Grouped by mesh identity, and the case that needs it is the **scale bake**: a scale-baked SDF is built on a *copy*
    of the mesh, so a per-shape loop re-bakes from the original — which still carries its own non-unit scale — once for
    every shape. At 4096 environments that is 8192 cooks and 8192 distinct hull meshes instead of two, and it is
    invisible at one environment, which is exactly why it is asserted rather than eyeballed.
    """
    hull = _Mesh()
    builder = _Builder(
        bodies=["finger"] * 8,
        shape_body=[0] * 8,
        shape_flags=[COLLIDE_SHAPES] * 8,
        shape_type=[CONVEX_MESH] * 8,
        sources=[hull] * 8,
        scales=[(2.0, 2.0, 2.0)] * 8,
    )
    installed(builder)
    hydroelastic_callback(("finger",), device="cpu")()

    distinct = {id(builder.shape_source[index]) for index in range(8)}
    assert len(distinct) == 1, "eight shapes, one mesh, one baked copy"
    baked = builder.shape_source[0]
    assert baked is not hull
    assert len(baked.cooks) == 1
    assert all(builder.shape_type[index] == MESH for index in range(8))
    assert all(tuple(builder.shape_scale[index]) == (1.0, 1.0, 1.0) for index in range(8))


def test_a_mesh_shared_at_unit_scale_is_cooked_once(installed):
    """The same de-duplication at unit scale, where the guard is the SDF itself rather than the bake."""
    hull = _Mesh()
    builder = _Builder(
        bodies=["finger"] * 4,
        shape_body=[0] * 4,
        shape_flags=[COLLIDE_SHAPES] * 4,
        shape_type=[CONVEX_MESH] * 4,
        sources=[hull] * 4,
    )
    installed(builder)
    hydroelastic_callback(("finger",), device="cpu")()
    assert len(hull.cooks) == 1, "four shapes, one mesh, one cook"


def test_a_non_unit_scale_is_baked_so_the_sdf_describes_the_real_geometry(installed):
    """``HydroelasticSDF._from_model`` refuses a shape whose SDF is not scale-baked, and baking is done on the mesh."""
    hull = _Mesh(vertices=[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    builder = _Builder(
        bodies=["finger"],
        shape_body=[0],
        shape_flags=[COLLIDE_SHAPES],
        shape_type=[CONVEX_MESH],
        sources=[hull],
        scales=[(2.0, 2.0, 2.0)],
    )
    installed(builder)
    hydroelastic_callback(("finger",), device="cpu")()

    baked = builder.shape_source[0]
    assert baked is not hull
    np.testing.assert_allclose(baked.vertices, hull.vertices * 2.0)
    assert tuple(builder.shape_scale[0]) == (1.0, 1.0, 1.0), "the world geometry is unchanged, the mesh now carries it"
    assert len(baked.cooks) == 1


def test_a_primitive_is_not_given_a_mesh_sdf_even_though_it_has_a_source(installed):
    """A ``MESH``-typed shape whose SDF exists is not re-cooked, and a primitive is left to ``finalize``."""
    builder = _Builder(
        bodies=["object"],
        shape_body=[0],
        shape_flags=[COLLIDE_SHAPES],
        shape_type=[BOX],
        sources=[None],
    )
    installed(builder)
    hydroelastic_callback(("object",), device="cpu")()
    assert builder.shape_type[0] == BOX
    assert builder.shape_flags[0] & HYDROELASTIC


def test_a_mesh_that_already_has_an_sdf_is_not_recooked(installed):
    """``Mesh.build_sdf`` raises on a second build, so an asset that ships its own SDF must be left alone.

    The finger's hull arrives without one, but the reference cup and any future mesh asset may not, and the difference
    between "already cooked" and "needs cooking" is the difference between a working scene and a build-time exception.
    """
    hull = _Mesh()
    hull.sdf = object()
    builder = _Builder(
        bodies=["finger"],
        shape_body=[0],
        shape_flags=[COLLIDE_SHAPES],
        shape_type=[CONVEX_MESH],
        sources=[hull],
    )
    installed(builder)
    hydroelastic_callback(("finger",), device="cpu")()
    assert hull.cooks == []
    assert builder.shape_type[0] == MESH, "the retype still happens: it is what makes finalize read the SDF"


def test_a_stiffness_list_that_does_not_match_the_shape_count_is_fatal(installed):
    """``kh`` is a parallel list; an off-by-one would put a pad's stiffness on a neighbouring shape.

    That reads as "hydroelastic changed nothing", which is the failure this module exists to avoid repeating, so the
    mismatch is refused rather than tolerated.
    """
    builder = _scene()
    builder.shape_material_kh = builder.shape_material_kh[:-1]
    installed(builder)
    with pytest.raises(RuntimeError, match="stiffness entries"):
        hydroelastic_callback(("cup_yellow",), device="cpu")()


def test_the_palm_is_left_alone_when_it_is_not_asked_for(installed):
    """Newton takes the hydroelastic path only for a pair whose *both* shapes are flagged.

    So the body list is a list of contact pairs, and leaving the palm off keeps palm-object on the point-contact model
    it has always been on — a controlled change to the grasp's interface rather than a new scene.
    """
    builder = installed(_scene())
    hydroelastic_callback(("cup_yellow", "panda_leftfinger"), device="cpu")()
    assert not builder.shape_flags[0] & HYDROELASTIC
    assert not builder.shape_flags[3] & HYDROELASTIC


# --------------------------------------------------------------------------- registration


def test_bind_hydroelastic_fires_once_and_removes_itself(installed):
    """Callbacks live on the physics class, and this stack builds more than one environment per process.

    A permanent registration would apply the first environment's contact model to every later one — including the ones
    that asked for the point-contact baseline.
    """
    manager = deps.NewtonManager
    installed(_scene())
    before = len(manager._callbacks)
    handle = bind_hydroelastic(("cup_yellow",))
    try:
        assert len(manager._callbacks) == before + 1
        manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
        assert handle.id not in manager._callbacks, "the callback must not survive its own event"
    finally:
        manager.deregister_callback(handle)

    later = installed(_scene())
    manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
    assert not later.shape_flags[1] & HYDROELASTIC, "a later scene must not inherit the contact model"


def test_hydroelastic_shape_indices_reads_the_finalized_model(monkeypatch):
    """The read-back that turns "we asked for hydroelastic" into "the solver was given hydroelastic"."""
    model = _Model(
        flags=np.array([0, HYDROELASTIC, COLLIDE_SHAPES, HYDROELASTIC | COLLIDE_SHAPES], dtype=np.int32)
    )
    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: model))
    assert hydroelastic_shape_indices() == [1, 3]


def test_hydroelastic_shape_indices_refuses_a_missing_model(monkeypatch):
    """An empty list and "there is no model" are different answers and must not be conflated."""
    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: None))
    with pytest.raises(RuntimeError, match="no finalized model"):
        hydroelastic_shape_indices()
