"""The third switch: the contact stiffness and damping the objects and the table carry.

``shape_material_ke`` and ``shape_material_kd`` are parallel lists, one entry per shape, written on the same
``MODEL_INIT`` window as the other two switches. Kept apart from the contact dimension because a stiffness is
a property of a pair's spring rather than of the friction cone's shape, and selected through
:func:`deps.newton_contact_shapes._select_shapes` like the others.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_contact_shapes import _select_shapes

if TYPE_CHECKING:  # pragma: no cover - the symbols resolve lazily at call time
    from isaaclab.physics import CallbackHandle


CONTACT_KE: float = 2500.0
"""Contact stiffness given to the objects and the table [N/m].

Newton's own default — ``ModelBuilder.add_shape``'s ``ke=2500``, which is what every shape in this scene carried before
this constant existed (measured on the built model: ``shape_material_ke`` is 2500 for the table, the cube and the plate
alike). On the MuJoCo path this is the number behind the shape's ``solref``, i.e. the spring the solver presses back
with, so it is the knob for "how far does a resting object sink into its support".
"""

CONTACT_KD: float = 100.0
"""Contact damping given to the objects and the table [N s/m]; Newton's default, paired with :data:`CONTACT_KE`.

Chosen with the stiffness rather than inherited: the damping ratio of a pair is ``kd / (2 sqrt(ke m))`` on the pair's
reduced mass ``m``, so raising ``ke`` alone makes the pair *less* damped. For the cube on the plate (``m`` = 0.109 kg)
and the plate on the table (0.215 kg) this value is within 20 % of critical at :data:`tasks.cfg.ManipulationTaskCfg`'s
shipped ``contact_ke``.
"""


def _write_contact_stiffness(builder: Any, indices: Sequence[int], *, ke: float, kd: float) -> None:
    """Writes a contact stiffness and damping onto the given shapes.

    Both live in parallel lists that ``add_shape`` appends one entry to per shape, exactly like the two friction
    coefficients, so the same guard applies: a list that does not match the shape count means the value cannot be
    addressed, and writing anyway would place it on whatever shape happens to sit at that index.

    Args:
        builder: The populated :class:`newton.ModelBuilder`.
        indices: Shape indices to write.
        ke: Contact stiffness [N/m].
        kd: Contact damping [N s/m].

    Raises:
        ValueError: If the stiffness is not positive or the damping is negative.
        RuntimeError: If a per-shape list does not match the shape count.
    """
    if not ke > 0.0 or kd < 0.0:
        raise ValueError(f"contact stiffness: ke={ke} kd={kd} must be a positive stiffness and a non-negative damping")
    for name, value in (("shape_material_ke", ke), ("shape_material_kd", kd)):
        entries = list(getattr(builder, name, None) or [])
        if len(entries) != int(builder.shape_count):
            raise RuntimeError(
                f"contact stiffness: builder has {len(entries)} {name} entries for {builder.shape_count} shapes, so "
                "the per-shape stiffness cannot be addressed; see Newton's ModelBuilder.add_shape"
            )
        for index in indices:
            getattr(builder, name)[int(index)] = float(value)


def contact_stiffness_callback(
    bodies: Sequence[str],
    *,
    ke: float = CONTACT_KE,
    kd: float = CONTACT_KD,
) -> Callable[[Any], None]:
    """Builds the ``MODEL_INIT`` callback that gives the named bodies' colliders a contact stiffness and damping.

    Returned rather than registered for the same reason as the other two: the selection and the write are the parts that
    fail silently, and both are testable against a stub builder.

    Args:
        bodies: Body-label substrings identifying the shapes to stiffen.
        ke: Contact stiffness [N/m]. See :data:`CONTACT_KE`.
        kd: Contact damping [N s/m]. See :data:`CONTACT_KD`.

    Returns:
        A callback taking the (unused) event payload.

    Raises:
        RuntimeError: At apply time, if the builder is unavailable.
    """

    def apply(_payload: Any = None) -> None:
        """Stiffens the matching shapes' contacts.

        Args:
            _payload: The event payload; ``MODEL_INIT`` carries none.

        Raises:
            RuntimeError: If the builder is unavailable.
        """
        NewtonManager = resolve_symbol("NewtonManager")[0]
        builder = NewtonManager._builder
        if builder is None:
            raise RuntimeError("contact stiffness: MODEL_INIT fired with no builder on the manager")

        found = _select_shapes(builder, bodies)
        indices = sorted({index for group in found.values() for index in group})
        _write_contact_stiffness(builder, indices, ke=ke, kd=kd)

    return apply


def bind_contact_stiffness(
    bodies: Sequence[str],
    *,
    ke: float = CONTACT_KE,
    kd: float = CONTACT_KD,
) -> CallbackHandle:
    """Registers :func:`contact_stiffness_callback` on ``MODEL_INIT``, **once**.

    One-shot for the reason the other two binders are: callbacks live on the physics *class* and this stack builds more
    than one environment per process, so a permanent registration would apply the first environment's stiffness to every
    later one, including the ones measuring the baseline.

    Args:
        bodies: Body-label substrings identifying the shapes to stiffen.
        ke: Contact stiffness [N/m]. See :data:`CONTACT_KE`.
        kd: Contact damping [N s/m]. See :data:`CONTACT_KD`.

    Returns:
        The callback handle, already deregistered once the event has fired.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    PhysicsEvent = resolve_symbol("PhysicsEvent")[0]
    callback = contact_stiffness_callback(bodies, ke=ke, kd=kd)
    registered: list[Any] = []

    def once(payload: Any = None) -> None:
        """Applies the stiffness, then unregisters itself.

        Args:
            payload: The event payload, forwarded to the callback.
        """
        for handle in registered:
            handle.deregister()
        registered.clear()
        callback(payload)

    registered.append(NewtonManager.register_callback(once, event=PhysicsEvent.MODEL_INIT))
    return registered[0]


def contact_stiffness() -> tuple[np.ndarray, np.ndarray]:
    """Returns the contact stiffness and damping of every shape of the **finalized** model.

    The read-back that turns "the scene asked for 250 kN/m" into "the solver was given 250 kN/m". Unlike the contact
    dimension there is no custom attribute to be missing — ``shape_material_ke``/``kd`` are plain model arrays — so what
    this separates is a write that never happened (or went to a builder's list that ``finalize`` copied before it) from
    one that did. A scene whose stiffness silently stayed at Newton's 2500 N/m rests its objects 0.85 mm into their
    support and reads downstream as a task that is merely hard.

    Returns:
        ``(ke, kd)``, each ``(shape_count,)`` float64, in shape order.

    Raises:
        RuntimeError: If no simulation has been started.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    model = NewtonManager.get_model()
    if model is None:
        raise RuntimeError("contact stiffness: no finalized model; the simulation has not been started")
    return (
        np.asarray(model.shape_material_ke.numpy(), dtype=np.float64),
        np.asarray(model.shape_material_kd.numpy(), dtype=np.float64),
    )
