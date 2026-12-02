"""The second switch: a contact's dimension and the two rotational coefficients it gates.

``condim`` is written as the ``mjc:condim`` custom attribute and the torsional and rolling levers as parallel
lists, on the ``MODEL_INIT`` window the hydroelastic flag also uses. It is registered by its own binder
because it is independent of that flag — a point contact has a dimension too. The two read-backs report what
the finalized model and the solver's MuJoCo model were actually built with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_contact_shapes import _select_shapes

if TYPE_CHECKING:  # pragma: no cover - the symbols resolve lazily at call time
    from isaaclab.physics import CallbackHandle


CONDIM_ATTRIBUTE: str = "mujoco:condim"
"""Key of the ``mjc:condim`` custom attribute in ``ModelBuilder.custom_attributes``.

The namespace-qualified key, not the plain name: the attribute is declared with ``namespace="mujoco"``, and
``ModelBuilder`` addresses custom attributes by ``f"{namespace}:{name}"``.
"""

CONTACT_CONDIM: int = 6
"""Contact dimension to give the grasping shapes [-]: normal, two sliding, torsional and two rolling terms.

Six rather than three, and the difference is *what a contact can resist*. A condim-3 contact carries a normal force and
two tangential forces at a point and no **moment** at all; a moment about the normal is torsional friction and one in
the tangent plane is rolling friction, and MuJoCo applies ``friction[1]`` and ``friction[2]`` only at ``condim >= 4``
and ``>= 6``. Six is therefore the smallest dimension at which the whole ``friction`` triple in the model is live.

**Why the rotational terms matter here.** Two flat pads pinching an object fix the distance across the closing axis and
nothing else: the object is otherwise free to pivot between them, and the two ways it does are exactly the two MuJoCo
adds at 4 and 6. Measured, the task's cube does both — it leans until a *face diagonal* (84.9 mm) rather than its side
(60 mm) faces the pads, and the pads are pushed from 59.9-62.5 mm apart at the close to 67.8-81.1 mm during the carry.
A normal-pressure distribution resists that partially, because a patch of pressure is a moment even without friction, so
six is not a claim that three cannot resist *any* rotation — it is the dimension at which friction is also allowed to.

**Why not on everything.** Newton resolves a pair's dimension as the **maximum** of the two shapes'
(``newton/_src/solvers/mujoco/kernels.py``, ``contact_params``, equal-priority branch: ``condim = wp.max(condim1,
condim2)``), so flagging the objects is enough to fix every object-pad, object-table and object-object contact. The
rest of the scene — pad-table, pad-arm, arm-table — is left at MuJoCo's default, because each extra dimension is an
extra constraint row and the solver's ``njmax`` is a fixed budget shared with the hydroelastic manifold: a
hydroelastic pad-object pair writes a contact per pressure facet, and spending rows on contacts no measurement in this
project touches is how a grasp loses its contacts to a budget rather than to physics.
"""

CONTACT_MU_TORSIONAL: float = 0.04
"""Torsional friction coefficient of the grasping shapes [m] — **a 40 mm lever**, and the only thing that resists the
free axis.

A lever arm, not a ratio: the resisting moment about the contact **normal** is this times the contact's normal force.
That normal is the jaws' *closing axis*, so this coefficient is all that stands between the object and the one rotation
two flat pads cannot block — the rotation a recording shows as the object twisting inside a closed grip while the width
the pads span does not change. The rotation in the *tangent* plane, which is the wedge, is
:data:`CONTACT_MU_ROLLING` instead. This task's two grasp defects are therefore the model's two rotational
coefficients, one each, and only one of them had ever been measured.

**It shipped at Newton's own 5 mm default until the sweep below, and that was never a measurement.** The lever beside it
was measured — rolling: 0.1 mm and 1 mm are inert, 10 mm is what holds the object — and this one was left inherited,
with the docstring below saying so. Measured afterwards on the same paired design (rotation about the closing axis in
the **hand frame**, per cycle, seeds 7 and 11, eight byte-identical layouts each, `tools.diag_grasp.cycle_seed`),
the 5 mm lever lets the cube creep **0.95 and 0.55 deg** in the median cycle and up to **25.0 deg** in the worst,
and 40 mm cuts that to a **0.25 deg** median and **0.50 / 1.00 deg** of maximum — better on **15 of 16 paired
layouts** and worse on one, by 0.6 deg. An 80 mm lever is better on 16 of 16 but its median is the same
**0.20-0.25 deg**, so 40 mm is the smaller value on the plateau and is what ships. **The blocked wedge does not move at
any lever tested** (20, 40 and 80 mm; paired medians within 0.05 deg, sign tests 3-4 and 4-4) and neither do the
placements (**8 of 8** in every arm), and the coefficient costs nothing measurable: the same arm runs **257.2 s against
the shipped 257.2**, and 181.6 against 181.1 at 120 Hz.

**Why the value is a modelling choice rather than a geometric one.** The Coulomb torsional limit for a uniform-pressure
square patch is roughly ``0.6`` times its half-width, which for the pads' 17.6 mm face is about **5.3 mm** — so
Newton's default is, suspiciously, the geometric answer, and it is the value at which the cube still creeps whole
degrees. What the sweep says is that a rubber pad on a rigid face resists twist far better than an idealised
uniform-pressure Coulomb patch does, which is also what the physical observation is: an object pinched at a few newtons
does not twist. The observable the value was chosen on is that rotation itself, not the patch's geometry.
"""

CONTACT_MU_ROLLING: float = 0.01
"""Rolling friction coefficient of the grasping shapes [m] — **a 10 mm lever**, and the thing that holds the object.

A lever arm, not a ratio: the resisting moment a contact can carry in the tangent plane is this times its normal force.
Newton's default is 0.0001 m — a tenth of a millimetre, and against the measured ~2 N pinch that is a resisting moment
of 0.2 mN.m, which is nothing. The measured points, on a **paired** design (three waves of 16 seeded layouts,
three configurations, nine runs, all on the same sixteen layouts, `tools/diag_grasp.cycle_seed`):

| rolling lever | succeeded | paired against the 0.1 mm default |
|---|---|---|
| 0.0001 m (Newton's default) | 30/48 = 62 % | — |
| 0.001 m | 33/48 = 69 % | +7 percentage points: 10x the lever buys almost nothing |
| 0.01 m | **47/48 = 98 %** | 17 gained, none lost, p = 1.5e-5 |

And at 3 the *dimension* it is gated behind does not matter at all: 26/48, paired against the 0.1 mm default with 15
gained and 11 lost, p = 0.56. So the sequence is: `condim` is the gate, the default lever behind the gate is inert, 1 mm
is not enough, and 10 mm is. The orders are consistent with the moment budget — the disturbance is a 2.1 N object
hanging from a contact patch a few millimetres off its centre, i.e. ~10 mN.m, and 10 mm of lever against the measured
pinch is tens of mN.m while 1 mm is single digits.

**Why this is not simply "more friction is better".** The lever is a wall-clock-free model parameter with no measured
cost here, but it is not physical evidence of a rubber pad: it is the number that makes a two-newton pinch hold. The
experiment that would justify the value from first principles is a sweep of the object's own moment about the contact
patch, which this project has not run.
"""


_VALID_CONDIM: tuple[int, ...] = (1, 3, 4, 6)
"""Contact dimensions MuJoCo defines. Two and five have no meaning and are refused rather than passed through.

MuJoCo's contact dimension is a *shape* of friction cone, not a count: 1 is frictionless, 3 is a slide-only cone, 4 adds
torsion and 6 is the full cone. A dimension of 2 or 5 does not exist, and neither the solver nor the constraint
allocator is guaranteed to reject it — the failure would be a contact that resists in a direction the model does not
describe, which is the class of error this module exists to make loud.
"""


def _write_contact_dimensions(
    builder: Any,
    indices: Sequence[int],
    *,
    condim: int,
    mu_torsional: float,
    mu_rolling: float,
) -> None:
    """Writes a contact dimension and the two rotational coefficients onto the given shapes.

    Split out from the callback so the write can be tested against a stub builder, which is where the mistakes are: the
    dimension lives in a **sparse dict** keyed by shape index rather than in a parallel list, and the two coefficients
    live in parallel lists that ``add_shape`` appends one entry to per shape. Mixing the two up writes a pad's value
    onto a neighbouring shape, which downstream reads as "raising condim changed nothing".

    Args:
        builder: The populated :class:`newton.ModelBuilder`.
        indices: Shape indices to write. Deliberately not range-checked: the override storage is a sparse dict, and an
            index that no shape owns is dropped by ``finalize`` without a word — which is why the caller reads the
            dimension back off the finalized model rather than trusting this call (see :func:`contact_dimensions`).
        condim: Contact dimension to write [-]. Must be in :data:`_VALID_CONDIM`.
        mu_torsional: Torsional friction lever arm [m].
        mu_rolling: Rolling friction lever arm [m].

    Raises:
        ValueError: If ``condim`` is not a dimension MuJoCo defines.
        RuntimeError: If the builder has no ``mjc:condim`` attribute, or a per-shape coefficient list that does not
            match the shape count. Both mean the value cannot be addressed, and skipping either would leave the model
            carrying a coefficient the solver never reads — the failure this module documents at the top.
    """
    if condim not in _VALID_CONDIM:
        raise ValueError(f"contact dimensions: condim={condim} is not one of MuJoCo's {list(_VALID_CONDIM)}")

    attribute = (getattr(builder, "custom_attributes", None) or {}).get(CONDIM_ATTRIBUTE)
    if attribute is None:
        raise RuntimeError(
            f"contact dimensions: the builder has no {CONDIM_ATTRIBUTE!r} custom attribute, so the contact's dimension "
            "cannot be addressed; call SolverMuJoCo.register_custom_attributes(builder) before the model is finalized"
        )
    values = attribute.values
    if values is None:
        # ``add_shape`` only allocates the dict when a shape passes ``custom_attributes``, and this scene passes none —
        # so the attribute exists with the *default* and no override storage at all. Newton's own Panda example does the
        # same thing for the same reason.
        values = {}
        attribute.values = values
    for index in indices:
        values[int(index)] = int(condim)

    # ``add_shape`` appends one entry per shape to each of these lists, in shape order, so index ``i`` of the list is
    # shape ``i``. Checked rather than assumed, and mutated in place — rebuilding the list would write to a copy and
    # leave the builder's own array untouched.
    for name, value in (
        ("shape_material_mu_torsional", mu_torsional),
        ("shape_material_mu_rolling", mu_rolling),
    ):
        entries = list(getattr(builder, name, None) or [])
        if len(entries) != int(builder.shape_count):
            raise RuntimeError(
                f"contact dimensions: builder has {len(entries)} {name} entries for {builder.shape_count} shapes, so "
                "the per-shape coefficient cannot be addressed; see Newton's ModelBuilder.add_shape"
            )
        for index in indices:
            getattr(builder, name)[int(index)] = float(value)


def contact_dimension_callback(
    bodies: Sequence[str],
    *,
    condim: int = CONTACT_CONDIM,
    mu_torsional: float = CONTACT_MU_TORSIONAL,
    mu_rolling: float = CONTACT_MU_ROLLING,
) -> Callable[[Any], None]:
    """Builds the ``MODEL_INIT`` callback that gives the named bodies' colliders a full contact dimension.

    Returned rather than registered for the same reason as :func:`hydroelastic_callback`: the selection and the write
    are testable against a stub builder, and they are the parts that fail silently.

    Args:
        bodies: Body-label substrings identifying the shapes to widen.
        condim: Contact dimension [-]. See :data:`CONTACT_CONDIM`.
        mu_torsional: Torsional friction lever arm [m]. See :data:`CONTACT_MU_TORSIONAL`.
        mu_rolling: Rolling friction lever arm [m]. See :data:`CONTACT_MU_ROLLING`.

    Returns:
        A callback taking the (unused) event payload.

    Raises:
        RuntimeError: At apply time, if the builder is unavailable.
    """

    def apply(_payload: Any = None) -> None:
        """Widens the matching shapes' contact dimension and sets their two coefficients.

        Args:
            _payload: The event payload; ``MODEL_INIT`` carries none.

        Raises:
            RuntimeError: If the builder is unavailable.
        """
        NewtonManager = resolve_symbol("NewtonManager")[0]
        builder = NewtonManager._builder
        if builder is None:
            raise RuntimeError("contact dimensions: MODEL_INIT fired with no builder on the manager")

        found = _select_shapes(builder, bodies)
        indices = sorted({index for group in found.values() for index in group})
        _write_contact_dimensions(
            builder,
            indices,
            condim=condim,
            mu_torsional=mu_torsional,
            mu_rolling=mu_rolling,
        )

    return apply


def bind_contact_dimensions(
    bodies: Sequence[str],
    *,
    condim: int = CONTACT_CONDIM,
    mu_torsional: float = CONTACT_MU_TORSIONAL,
    mu_rolling: float = CONTACT_MU_ROLLING,
) -> CallbackHandle:
    """Registers :func:`contact_dimension_callback` on ``MODEL_INIT``, **once**.

    One-shot for the reason :func:`bind_hydroelastic` is: callbacks live on the physics *class* and this stack builds
    more than one environment per process, so a permanent registration would apply the first environment's contact
    dimension — and its rolling coefficient — to every later one, including the ones measuring the baseline.

    Args:
        bodies: Body-label substrings identifying the shapes to widen.
        condim: Contact dimension [-]. See :data:`CONTACT_CONDIM`.
        mu_torsional: Torsional friction lever arm [m]. See :data:`CONTACT_MU_TORSIONAL`.
        mu_rolling: Rolling friction lever arm [m]. See :data:`CONTACT_MU_ROLLING`.

    Returns:
        The callback handle, already deregistered once the event has fired.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    PhysicsEvent = resolve_symbol("PhysicsEvent")[0]
    callback = contact_dimension_callback(
        bodies,
        condim=condim,
        mu_torsional=mu_torsional,
        mu_rolling=mu_rolling,
    )
    registered: list[Any] = []

    def once(payload: Any = None) -> None:
        """Applies the contact dimension, then unregisters itself.

        Args:
            payload: The event payload, forwarded to the callback.
        """
        for handle in registered:
            handle.deregister()
        registered.clear()
        callback(payload)

    registered.append(NewtonManager.register_callback(once, event=PhysicsEvent.MODEL_INIT))
    return registered[0]


def contact_dimensions() -> np.ndarray:
    """Returns the contact dimension of every shape of the **finalized** model.

    The read-back that separates "the scene asked for six" from "the solver was given six". Unlike the rolling
    coefficient, whose absence is invisible once the model is built, this one is *readable* — and reading it is the
    only way to tell a scene that was widened from one where the write went to an attribute nothing consumes. The
    distinction is live: a builder without the ``mjc:condim`` custom attribute raises here rather than reporting
    MuJoCo's default of 3 for every shape, which is what an earlier version of ``tools/diag_friction.py`` did — it
    could not tell "defaulted to 3" from "not present at all", and so could not have detected this feature's absence.

    Returns:
        ``(shape_count,)`` integer contact dimensions, in shape order.

    Raises:
        RuntimeError: If no simulation has been started, or if the model carries no ``mujoco:condim`` attribute.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    model = NewtonManager.get_model()
    if model is None:
        raise RuntimeError("contact dimensions: no finalized model; the simulation has not been started")
    attribute = getattr(getattr(model, "mujoco", None), "condim", None)
    if attribute is None:
        raise RuntimeError(
            "contact dimensions: the finalized model has no mujoco:condim attribute, so no shape's contact dimension "
            "can be read; the attribute was registered on a different builder than the one that was finalized"
        )
    return np.asarray(attribute.numpy(), dtype=np.int64)


def solver_contact_dimensions() -> np.ndarray:
    """Returns, per **Newton shape**, the contact dimension of the MuJoCo geom the solver built for it.

    One step further out than :func:`contact_dimensions`: that one reads the Newton model the solver was handed, this
    one reads the MuJoCo model the solver constructed from it. They can disagree — the solver emits a geom only for a
    shape it can represent, and resolves the dimension as the **maximum** over the pair, so a shape at 3 can end up in a
    contact at 6 — and the disagreement is the point: a scene that widened its objects and still collides with no
    moments is visible only here.

    Per *shape* rather than per geom because the solver keeps its own ``newton_shape_to_mjc_geom`` mapping, and shapes
    have labels while geoms do not. The counts differ sharply: this scene's 59 shapes collapse to 15 geoms, because
    every visual mesh produces none.

    Returns:
        ``(shape_count,)`` integer contact dimensions, with ``-1`` where a shape produced no geom — a visual mesh, or
        geometry the solver could not represent.

    Raises:
        RuntimeError: If no solver has been built, or it carries no MuJoCo model or no shape-to-geom mapping — the
            scene is not on the MuJoCo path.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    solver = getattr(NewtonManager, "_solver", None)
    mjw_model = getattr(solver, "mjw_model", None)
    if mjw_model is None:
        raise RuntimeError(
            f"contact dimensions: no MuJoCo model on the solver ({type(solver).__name__ if solver else None}), so no "
            "geom's contact dimension can be read; the scene is not running the MuJoCo solver"
        )
    geom_condim = getattr(mjw_model, "geom_condim", None)
    mapping = getattr(solver, "newton_shape_to_mjc_geom", None)
    if geom_condim is None or mapping is None:
        raise RuntimeError(
            "contact dimensions: the solver's MuJoCo model carries no geom_condim array or no "
            "newton_shape_to_mjc_geom mapping, so a shape's dimension cannot be resolved"
        )
    geoms = np.asarray(geom_condim.numpy(), dtype=np.int64).reshape(-1)
    index = np.asarray(mapping.numpy(), dtype=np.int64).reshape(-1)
    resolved = np.full(index.shape[0], -1, dtype=np.int64)
    known = (index >= 0) & (index < geoms.shape[0])
    resolved[known] = geoms[index[known]]
    return resolved
