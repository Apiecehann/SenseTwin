"""The names the declared Newton moved, put back where the vendored checkout imports them.

This framework declares a Newton **newer than the one the vendored Isaac Lab was built against** (``deps/pins.py``, and
``docs/01-dependencies`` §9 states why). A rename or a removal in the new Newton is then an ``ImportError`` — or an
``AttributeError`` on the first scene build — in a package this repository does not own: ``thrid-party/`` is read-only,
and an edit there would be untracked and would not survive.

So the gap is bridged *here*, in the one module allowed to touch the stack. Three tables, because the three kinds of move
need three kinds of repair (``docs/04-hardware`` §14.7 tabulates the renames, the removals and the shape-BVH move):

* :data:`RENAMED` — the object the retired name resolved to came back under a new spelling on another module. The old
  name is **set** to that object. It is set rather than wrapped because Newton kept the enum's members and values
  across the rename, so the two spellings really are one object and a flag read through either makes the same decision.
* :data:`REMOVED` — the object came back under a new spelling on the **same** class, and it is created per instance, so
  a second class-level reference to it would be ``None`` forever. The retired name is restored as a descriptor that
  reads and writes the new one, and the name is registered in ``Model._CORE_ATTRIBUTE_SPECS`` as well, because a model
  view resolves an attribute twice — once by ``getattr`` on the source and once through ``Model.get_attribute_frequency``
  — and the second is a lookup in that registry rather than an attribute access.
* :data:`RESTORED` — a **function** left a public namespace entirely rather than moving within one, and what does its
  job now is a method on the object the caller already holds. The retired name is restored as a call to that method.
  This is the one table whose replacement *behaves differently* if it is guessed: refitting a shape BVH is
  ``Model.bvh_refit_shapes`` and rebuilding it is ``Model.bvh_build_shapes``, and calling one where the other belongs
  leaves every ray tested against stale bounds.

Timing is the whole of the difficulty, and it is different for the three tables. The vendored packages bind the renamed
names at *their* module scope, so an alias has to be applied before the first ``isaaclab*`` import of the process and
cannot be applied afterwards; the removed names are read when a scene builds its articulation buffers, and the restored
calls are made on every rendered frame, both long after any import. All three are applied from the seam's import funnels
— :func:`deps._upstream.resolve_symbol` and :func:`deps.facts._import_stack` — rather than from this module's own
import, which would make ``import deps`` cost a Newton import and fail on a machine with no simulator at all.

The probe the tests use is the three tables themselves: a row is a claim that the retired name is reachable and does
what it says, and ``tests/deps/test_compat.py`` asserts exactly that against the installed Newton, plus the ones that
matter — that the vendored manager imports, that an articulation's target buffers resolve, and that a camera read
reaches the shape refit.
"""

from __future__ import annotations

import importlib
from typing import Any, NamedTuple

__all__ = ["REMOVED", "RENAMED", "RESTORED", "Removed", "Renamed", "Restored", "apply"]


class Renamed(NamedTuple):
    """A name Newton moved from one module to another, taking the object with it."""

    carrier: str
    """Dotted path to the object the retired name has to appear on."""

    retired: str
    """The name no longer provided."""

    source: str
    """Dotted path to the object that provides :attr:`current`."""

    current: str
    """The name the object lives under now."""

    moved_in: str
    """The Newton version that made the move. Documentation only; nothing here compares versions."""


class Removed(NamedTuple):
    """A name Newton removed from a class, where what it named came back under a new spelling."""

    carrier: str
    """Dotted path to the class the retired name has to appear on."""

    retired: str
    """The name no longer provided."""

    current: str
    """The name the object lives under now, on that same class."""

    moved_in: str
    """The Newton version that made the move. Documentation only; nothing here compares versions."""


class Restored(NamedTuple):
    """A module attribute Newton removed outright, put back as a call to whatever does the job now."""

    carrier: str
    """Dotted path to the module the retired name has to appear on."""

    retired: str
    """The name no longer provided."""

    source: str
    """Dotted path to the module that provides the function doing the same job, or empty when the replacement is a
    **method on the first argument** — which is the shape a :class:`newton.Model`-owned operation takes."""

    function: str
    """The name of that function."""

    moved_in: str
    """The Newton version that made the move. Documentation only; nothing here compares versions."""


#: Every rename this bridge knows about.
#:
#: One row. ``SolverNotifyFlags`` became ``ModelFlags`` in Newton 1.5 and is what the vendored ``isaaclab_newton`` and
#: ``isaaclab`` bind at module scope: ``newton_manager.py`` imports it at line 34 for the annotation of its own
#: ``add_model_change``, and ``isaaclab.envs.mdp.events`` imports it again inside three event terms. Everything the repo
#: cannot import without it is that one name — measured, ``isaaclab_newton.physics.newton_manager``,
#: ``isaaclab_contrib.deformable.coupled_mjwarp_vbd_manager`` and ``isaaclab.envs.mdp.events`` each import cleanly once
#: this row is applied and none of them does before.
RENAMED: tuple[Renamed, ...] = (
    Renamed(
        carrier="newton.solvers",
        retired="SolverNotifyFlags",
        source="newton",
        current="ModelFlags",
        moved_in="1.5",
    ),
)

#: Every removal this bridge knows about.
#:
#: Two rows, and one move. Newton 1.5 retired `Control.joint_target_pos` and `Control.joint_target_vel` in favour of
#: `joint_target_q` and `joint_target_qd`, and left a descriptor behind that raises `AttributeError` on read *and* on
#: write naming the replacement. `isaaclab_newton`'s `articulation_data.py` binds both by name — ``get_attribute(
#: "joint_target_pos", control)`` — so every articulation in every scene this repository builds reads through the
#: retired spelling, which is measured: without this row, one scene-taking test of
#: ``tests/integration/test_tactile_pad.py`` fails with ``AttributeError: Control.joint_target_pos was removed in
#: Newton 1.5``.
REMOVED: tuple[Removed, ...] = (
    Removed(carrier="newton.Control", retired="joint_target_pos", current="joint_target_q", moved_in="1.5"),
    Removed(carrier="newton.Control", retired="joint_target_vel", current="joint_target_qd", moved_in="1.5"),
)

#: Every module attribute Newton removed and this bridge puts back, spelled as a call to what does the job now.
#:
#: Two rows, one namespace. The Newton the vendored stack was built against re-exported both a shape-BVH **build** and a
#: shape-BVH **refit** through its public ``newton.geometry`` namespace; the declared Newton emptied that namespace of
#: everything but two deprecated match constants and moved the work onto :class:`newton.Model`, as
#: ``bvh_build_shapes``/``bvh_refit_shapes``. What the vendored Warp renderer calls each for is stated at its own call
#: sites: ``build_bvh_shape`` once when the sensor is built ("Newton v1.2.0rc2 made shape-BVH construction explicit"),
#: and ``refit_bvh_shape`` on **every frame** ("Refit the shape BVH against the current state since env body poses move
#: every frame").
#:
#: Measured: without the first row every camera read fails with ``AttributeError: module 'newton.geometry' has no
#: attribute 'refit_bvh_shape'``, which reaches a reader as "camera ... has no buffers yet". And the two are not
#: interchangeable: the first replacement this row carried was ``compute_shape_world_transforms_launch``, which only
#: refreshes ``model.bvh_shape_world_transforms`` and leaves the tree's bounds where they were — a scene camera looking
#: at static geometry still drew, and the wrist camera, whose whole subject moves, drew a **5-colour flat frame**
#: (``tests/integration/test_camera_render.py``). A refit has to be a refit.
RESTORED: tuple[Restored, ...] = (
    Restored(
        carrier="newton.geometry",
        retired="refit_bvh_shape",
        source="",
        function="bvh_refit_shapes",
        moved_in="1.6",
    ),
    Restored(
        carrier="newton.geometry",
        retired="build_bvh_shape",
        source="",
        function="bvh_build_shapes",
        moved_in="1.6",
    ),
)

_APPLIED: tuple[str, ...] | None = None
"""What :func:`apply` has put back, ``"<carrier>.<retired>"``, or ``None`` before the first call."""


class _Forward:
    """A retired class attribute that reads and writes the attribute that replaced it.

    A plain second reference will not do here: the array the name resolves to is created per instance in ``__init__``,
    so a class-level copy of it is ``None`` for every object. This is the descriptor Newton's own ``RemovedAttribute``
    would be if it forwarded instead of raising, and it forwards on read, on write and on delete because the vendored
    code does all three through ``ModelView.get_attribute``/``set_attribute``.
    """

    __slots__ = ("_current",)

    def __init__(self, current: str) -> None:
        self._current = current

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return getattr(instance, self._current)

    def __set__(self, instance: Any, value: Any) -> None:
        setattr(instance, self._current, value)

    def __delete__(self, instance: Any) -> None:
        delattr(instance, self._current)


def _resolve(path: str) -> Any:
    """Returns the object a dotted path names, importing the longest module prefix of it.

    Args:
        path: A dotted path, e.g. ``"newton.solvers"`` or ``"newton.Control"``.

    Returns:
        The object.

    Raises:
        ImportError: If no prefix of the path is importable.
    """
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            target: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for part in parts[cut:]:
            target = getattr(target, part)
        return target
    raise ImportError(f"no importable prefix of {path!r}")


def _frequency_of(Model: Any, current: str) -> Any:
    """Returns the attribute frequency the name :attr:`current` is registered under.

    ``joint_target_q`` is not in the core registry — its frequency is chosen per build from
    ``newton.use_coord_layout_targets`` — while ``joint_target_qd`` is. Both are asked the same way here so a row does
    not have to say which kind it is.

    The retired name **must** be registered with the same frequency as the name it forwards to, and not with the one
    it had before the rename: the array a read returns is literally the new array, so any other frequency would state a
    row width the array does not have.
    """
    spec = Model._CORE_ATTRIBUTE_SPECS.get(current)
    if spec is not None:
        return spec.frequency
    newton = importlib.import_module("newton")
    frequency = Model.AttributeFrequency
    return frequency.JOINT_COORD if newton.use_coord_layout_targets else frequency.JOINT_DOF


def _apply_renamed() -> list[str]:
    """Sets every renamed name back where the vendored checkout imports it."""
    applied: list[str] = []
    for row in RENAMED:
        try:
            carrier = _resolve(row.carrier)
            source = _resolve(row.source)
        except ImportError:  # Newton absent, or the carrier gone: nothing to bridge onto
            continue
        if hasattr(carrier, row.retired):
            continue
        target = getattr(source, row.current, None)
        if target is None:
            # The *new* name is gone too, so this is a Newton this bridge does not know and guessing would be worse
            # than the ImportError the vendored package will raise with the name it actually wanted.
            continue
        setattr(carrier, row.retired, target)
        applied.append(f"{row.carrier}.{row.retired}")
    return applied


def _apply_removed() -> list[str]:
    """Restores every removed name as a forward to its replacement, and registers its attribute frequency."""
    applied: list[str] = []
    carriers_present = False
    for row in REMOVED:
        try:
            carrier = _resolve(row.carrier)
        except ImportError:
            continue
        carriers_present = True
        # A name Newton still provides is left as Newton provides it, whether that is the working original or a
        # descriptor that raises. `hasattr` is the whole test: the descriptor Newton leaves behind answers `False`,
        # which is exactly the state this row exists to repair. There is deliberately no check that `current` exists —
        # it is an *instance* attribute with no class-level value, so the class cannot be asked, and a Newton that has
        # moved the replacement again fails at the read with its own name in the message.
        if hasattr(carrier, row.retired):
            continue
        setattr(carrier, row.retired, _Forward(row.current))
        applied.append(f"{row.carrier}.{row.retired}")
    if not carriers_present:
        return applied
    try:
        Model = _resolve("newton.Model")
    except ImportError:
        return applied
    registry = Model._CORE_ATTRIBUTE_SPECS
    for row in REMOVED:
        if row.retired in registry:
            continue
        frequency = _frequency_of(Model, row.current)
        registry[row.retired] = Model.AttributeSpec(frequency, alias_of=row.current)
        applied.append(f"newton.Model.attribute_specs[{row.retired!r}]")
    return applied


def _apply_restored() -> list[str]:
    """Puts back every module attribute Newton removed, as a forward to whatever does the same job.

    Unlike :data:`RENAMED` nothing has to be early here: the vendored call sites reach these names through their module
    on every call rather than binding them at import, so a plain attribute on the module is enough however late it is
    set.
    """
    applied: list[str] = []
    for row in RESTORED:
        try:
            carrier = _resolve(row.carrier)
        except ImportError:
            continue
        if hasattr(carrier, row.retired):
            continue
        if row.source:
            try:
                source = _resolve(row.source)
            except ImportError:
                continue
            target = getattr(source, row.function, None)
            if target is None:
                continue

            def forward(*args: Any, _target: Any = target, **kwargs: Any) -> Any:
                return _target(*args, **kwargs)

        else:
            # The replacement is a method on the object the caller already holds, which is the shape a
            # `newton.Model`-owned operation takes: `refit_bvh_shape(model, state)` is `model.bvh_refit_shapes(state)`.
            # Bound at call time rather than captured, because the method belongs to the *instance* the renderer
            # passes and not to a class this module could have resolved while bridging.
            def forward(obj: Any, *args: Any, _name: str = row.function, **kwargs: Any) -> Any:
                return getattr(obj, _name)(*args, **kwargs)

        forward.__name__ = row.retired
        forward.__qualname__ = row.retired
        setattr(carrier, row.retired, forward)
        applied.append(f"{row.carrier}.{row.retired}")
    return applied


def apply() -> tuple[str, ...]:
    """Puts every retired name back where the vendored checkout reaches for it.

    Idempotent, and cheap after the first call: a name the carrier already provides is left exactly as it is, which is
    what makes this safe to call from every import funnel rather than once at a guessed moment.

    Returns:
        The names this process has put back, ``"<carrier>.<retired>"``, in the order they were restored, followed by
        the registry entries. The same tuple on every call — a caller reporting the bridge reports what is in effect,
        not what this call happened to do.
    """
    global _APPLIED
    if _APPLIED is not None:
        return _APPLIED
    _APPLIED = tuple(_apply_renamed() + _apply_removed() + _apply_restored())
    return _APPLIED
