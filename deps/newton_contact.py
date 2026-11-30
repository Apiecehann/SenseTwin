"""Newton's contact model: the shape-level switches that no configuration in this stack can reach.

Newton's collision pipeline offers a second contact model besides GJK/MPR point contacts, and its own documentation
describes it as *"distributed contact areas instead of point contacts ... for manipulation and compliant surfaces"*.
That is the model a grasp wants. A point contact carries a force and nothing else, so an object held between two pads
is balanced on two points and pivots about them whatever the friction is; a **hydroelastic** contact carries a
*pressure distribution* over the overlapping area, so the pads can resist a moment the way a real rubber pad does.

The model is selected per shape — :attr:`newton.ModelBuilder.ShapeConfig.is_hydroelastic`, and *both* shapes of a pair
must have it — and that field has no seam in this stack:

* ``newton.ModelBuilder`` is reachable only from :mod:`deps`;
* ``isaaclab_newton``'s :class:`~isaaclab_newton.physics.NewtonCfg` exposes ``default_shape_cfg`` as a
  :class:`~isaaclab_newton.physics.NewtonShapeCfg`, which declares only ``margin`` and ``gap``, and
  :func:`~isaaclab.utils.configclass.checked_apply` raises if the target lacks a field rather than skipping it — so
  adding the flag there is an upstream edit, and upstream's tree is read-only here;
* a scene-wide default would not be enough anyway: the USD importer builds each collision shape field-by-field with
  ``builder.default_shape_cfg`` only as a *per-field* fallback, so a default set on the builder does not reach a shape
  that the importer already specified.

What is left is the builder itself, between the scene being loaded and ``finalize()`` turning it into a model — and that
window is public: :meth:`~isaaclab_newton.physics.NewtonManager.start_simulation` dispatches
:attr:`~isaaclab.physics.PhysicsEvent.MODEL_INIT` *after* the builder is populated and *before* ``finalize``. This
module registers a callback on that event. It is the same seam ``isaaclab_contrib`` uses for deformables (through
``NewtonManager._post_replicate_hooks``), except that ``MODEL_INIT`` also covers the non-replicated build path.

**Two shape kinds, two mechanisms.** ``finalize`` generates a texture SDF for a *primitive* that is flagged
hydroelastic — ``BOX``, ``SPHERE``, ``CAPSULE``, ``CYLINDER``, ``CONE``, ``ELLIPSOID`` — so flagging is the whole job
for the object. It does **not** for anything else, and ``CONVEX_MESH`` is anything else: ``_create_primitive_mesh``
returns ``None`` for it, ``finalize`` falls back to an empty SDF, and ``HydroelasticSDF._from_model`` then either
raises or silently produces contacts with no area. Upstream's own Panda example handles that by putting the SDF on the
*mesh* instead, so the flag is applied here only after this module has done the same: the collision hull's
:class:`newton.Mesh` gets a scale-baked SDF and the shape is retyped to ``MESH``, which is the branch ``finalize``
reads an existing SDF from. The geometry is unchanged — the source mesh already *is* the convex hull.

**What is deliberately not done here.** The pads are made compliant, not soft-bodied. A true deformable pad (a
tetrahedral FEM, as the reference project's tactile sensor uses) needs a soft-body solver, and this stack's
``SolverMuJoCo`` has no particle or soft-body path at all. Hydroelastic SDF contact is Newton's in-stack equivalent:
the same distributed-area idea, expressed as a stiffness field over rigid geometry rather than as a simulated solid.

**The second switch in the same window: a contact's dimension.** A MuJoCo contact is a *dimension-tuple*, not a force:
``condim=3`` is the normal plus two sliding directions, ``4`` adds a **torsional** term (a moment about the contact
normal) and ``6`` adds two **rolling** terms (moments in the tangent plane). Newton carries all three friction
coefficients into the model regardless — ``ShapeConfig.mu_torsional`` defaults to 0.005 and ``mu_rolling`` to 0.0001 —
and MuJoCo then never reads the last two unless ``condim`` says to. So a scene can carry a rolling-friction coefficient
and have no rolling friction, which is the same failure shape as a friction set to Newton's default of 1.0 and read as
"friction is not the limit" (see :data:`tasks.move_cup.assets.CONTACT_FRICTION`): the number is in the model and not in
the physics. ``condim`` has no configuration seam either — it is the ``mjc:condim`` *custom attribute*
(``ModelBuilder.CustomAttribute(name="condim", ..., usd_attribute_name="mjc:condim")``, registered by
``SolverMuJoCo.register_custom_attributes``), so this module writes it on the same ``MODEL_INIT`` window.

The two switches are independent — a point contact has a dimension too — and they are registered separately for that
reason. :func:`contact_dimension_callback` is the second one.

**Where the halves live.** The selection step all three switches share is in :mod:`deps.newton_contact_shapes`.
The hydroelastic flag and the mesh SDF that has to back it are in :mod:`deps.newton_contact_hydro`. The
contact dimension and its two rotational coefficients are in :mod:`deps.newton_contact_dimension`, and the
contact stiffness and damping are in :mod:`deps.newton_contact_stiffness`. This file keeps the docstring
above, the ``__all__`` below and the import path every caller already uses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from deps._upstream import resolve_symbol

if TYPE_CHECKING:  # pragma: no cover - the symbols resolve lazily at call time
    from isaaclab.physics import CallbackHandle

__all__ = [
    "CONTACT_CONDIM",
    "CONTACT_KE",
    "CONTACT_KD",
    "CONTACT_MU_ROLLING",
    "CONTACT_MU_TORSIONAL",
    "HYDROELASTIC_KH",
    "HYDROELASTIC_MAX_RESOLUTION",
    "HYDROELASTIC_NARROW_BAND",
    "bind_contact_dimensions",
    "bind_contact_stiffness",
    "bind_hydroelastic",
    "contact_dimension_callback",
    "contact_dimensions",
    "contact_stiffness",
    "contact_stiffness_callback",
    "hydroelastic_callback",
    "hydroelastic_shape_indices",
    "solver_contact_dimensions",
]

from deps.newton_contact_dimension import (
    CONDIM_ATTRIBUTE,
    CONTACT_CONDIM,
    CONTACT_MU_ROLLING,
    CONTACT_MU_TORSIONAL,
    _VALID_CONDIM,
    _write_contact_dimensions,
    bind_contact_dimensions,
    contact_dimension_callback,
    contact_dimensions,
    solver_contact_dimensions,
)
from deps.newton_contact_hydro import (
    HYDROELASTIC_KH,
    HYDROELASTIC_MAX_RESOLUTION,
    HYDROELASTIC_NARROW_BAND,
    _PRIMITIVE_SDF_TYPES,
    _attach_mesh_sdf,
    bind_hydroelastic,
    hydroelastic_callback,
    hydroelastic_shape_indices,
)
from deps.newton_contact_shapes import (
    _UNIT_SCALE,
    _round_scale,
    _select_shapes,
)
from deps.newton_contact_stiffness import (
    CONTACT_KD,
    CONTACT_KE,
    _write_contact_stiffness,
    bind_contact_stiffness,
    contact_stiffness,
    contact_stiffness_callback,
)
