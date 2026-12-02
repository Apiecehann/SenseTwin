"""The shape-selection step every contact switch shares.

A switch is handed body-label substrings, and turning them into shape indices — match the *body* label
case-insensitively, keep only colliding shapes, refuse a token that matched nothing — is the same step for
all three. The scale comparison the hydroelastic mesh bake needs sits here for the same reason: more than
one caller reads it.
"""

from __future__ import annotations

from typing import Any, Sequence

from sensetwin.sim.backends._upstream import resolve_symbol


_UNIT_SCALE: float = 1.0e-6
"""Tolerance for calling a shape's scale unit, and for calling two scales the same [-].

One micron on a scale factor is far below anything this task's geometry distinguishes — the finger hull spans 26 mm —
while being far above float noise on a literal ``1.0``.
"""


def _round_scale(scale: Sequence[float]) -> tuple[float, ...]:
    """Rounds a shape scale so that two copies of the same factor compare equal.

    Args:
        scale: The three scale factors of a shape.

    Returns:
        The factors rounded to :data:`_UNIT_SCALE`.
    """
    return tuple(round(float(value) / _UNIT_SCALE) for value in scale)


def _select_shapes(builder: Any, bodies: Sequence[str]) -> dict[str, list[int]]:
    """Finds every colliding shape whose *body* label contains each token.

    Matched on the **body** label rather than the shape's own, because the two differ in exactly the way that matters
    here: a finger body owns a colliding hull under ``/collisions/`` *and* several visual meshes under ``/visuals/``,
    and only the former carries ``COLLIDE_SHAPES``. Matching shape labels would need the caller to know that private
    path convention; requiring the collision flag makes it unnecessary.

    Case-insensitively, and on the *label* rather than on a prim path, because the two disagree: the task names its
    objects ``cup_yellow`` and the prim the importer produces is ``Cup_yellow``. An exact-case match silently selects
    nothing, which is how an earlier probe in this project came to report that the pads never touched the object.

    Args:
        builder: The populated :class:`newton.ModelBuilder`.
        bodies: Body-label substrings identifying the shapes to make compliant.

    Returns:
        Token to the shape indices it matched, in builder order.

    Raises:
        RuntimeError: If a token matched no colliding shape. That means the caller's model of the scene is wrong, and
            proceeding would apply the contact model to a subset of the grasp and report a grasp failure that is really
            a selection failure.
    """
    labels = list(getattr(builder, "body_label", None) or [])
    shape_body = list(getattr(builder, "shape_body", None) or [])
    collide_shapes = int(resolve_symbol("ShapeFlags")[0].COLLIDE_SHAPES)
    found: dict[str, list[int]] = {token: [] for token in bodies}
    for index in range(int(builder.shape_count)):
        if not int(builder.shape_flags[index]) & collide_shapes:
            continue
        body = int(shape_body[index]) if index < len(shape_body) else -1
        if not 0 <= body < len(labels):
            continue
        label = labels[body].lower()
        for token in bodies:
            if token.lower() in label:
                found[token].append(index)
    missing = [token for token, indices in found.items() if not indices]
    if missing:
        raise RuntimeError(
            f"hydroelastic: no colliding shape belongs to a body matching {missing}; "
            f"the scene has {len(labels)} bodies, and the tokens that did match are "
            f"{ {token: len(indices) for token, indices in found.items() if indices} }"
        )
    return found
