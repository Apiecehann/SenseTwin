"""Geometry provenance and the shape evidence warnings.

The engine trusts the shapes a scene declares. Two situations still need to
reach the operator:

* ``GeometryFallbackWarning`` - the scene declared no shape for a contact body,
  so the engine assumed one. This is emitted by default because it silently
  changes the physics.
* ``GeometryAuditWarning`` - an audit run (``audit_geometry=True``) found a
  declared shape that the engine does not recognise. Declared shapes are never
  rejected, only reported.

Both derive from :class:`GeometryEvidenceWarning`, so a caller can silence the
whole family or turn it into an error without touching the engine.
"""
from __future__ import annotations

import warnings

from .layer2.common import SHAPES, SHELLS

DECLARED = "declared"
FALLBACK = "fallback"
AUTHORED = "authored"

KNOWN_SHAPES = frozenset(SHAPES) | frozenset(SHELLS) | frozenset(
    {"fixed_wall", "flat_plate", "solid_cylinder", "rail_supported"}
)


class GeometryEvidenceWarning(UserWarning):
    """Base class for every shape evidence report from the engine."""


class GeometryFallbackWarning(GeometryEvidenceWarning):
    """A contact body had no declared shape, so the engine assumed one."""


class GeometryAuditWarning(GeometryEvidenceWarning):
    """A declared shape is outside the engine's shape registry."""


def declare_shape(body, role: str, *, assume: str = "solid_block") -> tuple[str, str]:
    """Return ``(shape, source)`` for one contact body.

    ``source`` is ``"declared"`` when the scene authored a shape and
    ``"fallback"`` when ``assume`` had to be substituted. A fallback always
    warns: the caller sees that the physics is running on an assumption.
    """
    declared = body.get("shape") if isinstance(body, dict) else None
    if declared:
        return str(declared), DECLARED
    warnings.warn(
        f"{role} body declares no shape; assuming {assume!r}. "
        "Declare the shape in the scene geometry to silence this warning.",
        GeometryFallbackWarning,
        stacklevel=3,
    )
    return assume, FALLBACK


def audit_declared_shape(observation, role: str, shape: str) -> str | None:
    """Report a declared shape the engine does not know, when auditing."""
    if not getattr(observation, "audit_geometry", False) or not shape:
        return None
    if shape in KNOWN_SHAPES:
        return None
    message = (f"{role} declared shape {shape!r} is not in the engine shape "
               "registry; the engine still uses it as declared.")
    warnings.warn(message, GeometryAuditWarning, stacklevel=3)
    return message


def record_geometry_audit(observation, messages) -> None:
    """Store the audit findings on the observation in stable order."""
    kept = tuple(message for message in messages if message)
    observation.geometry_audit = kept

