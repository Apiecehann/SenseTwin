"""Compatibility facade for the geometry provenance warnings."""
from __future__ import annotations

from .evidence.warnings import (
    AUTHORED,
    DECLARED,
    FALLBACK,
    KNOWN_SHAPES,
    GeometryAuditWarning,
    GeometryEvidenceWarning,
    GeometryFallbackWarning,
    audit_declared_shape,
    declare_shape,
    record_geometry_audit,
)

__all__ = [
    "AUTHORED",
    "DECLARED",
    "FALLBACK",
    "KNOWN_SHAPES",
    "GeometryAuditWarning",
    "GeometryEvidenceWarning",
    "GeometryFallbackWarning",
    "audit_declared_shape",
    "declare_shape",
    "record_geometry_audit",
]
