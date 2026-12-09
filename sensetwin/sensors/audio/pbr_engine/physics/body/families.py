"""The legacy mode families, the face each radiates from, and its model class.

Every label a body compiler can emit is listed here exactly once. ``COHERENT``
means the compiler tracks the mode's surface shape, so the exact Rayleigh
integral can supply both its pickup and its gain. ``DIFFUSE`` means it does
not: only a statistical magnitude is claimed, and the exact integral's phase
must not be attached to it.

The exact-integral migration reads this table; ``test_body_family_coverage``
keeps it in step with what the compilers actually emit.
"""
from __future__ import annotations

COHERENT = "coherent"
DIFFUSE = "diffuse"

# label -> (face kind used by physics.faces, model class)
FAMILIES = {
    "plate": ("panel", COHERENT),
    "plate_11": ("panel", COHERENT),
    "cavity": ("panel", COHERENT),
    "frame": ("cosine_tread", COHERENT),
    "shell": ("wall", COHERENT),
    "axial_shell": ("wall", COHERENT),
    "axisymmetric": ("cap", COHERENT),
    "floor": ("disk", COHERENT),
    "wall_junction": ("wall", COHERENT),
    "air_column": ("disk_piston", COHERENT),
    "support_heave": ("piston", COHERENT),
    "support_rock": ("tilt", COHERENT),
    "bend": ("piston", DIFFUSE),
    "axial": ("piston", DIFFUSE),
    "torsion": ("piston", DIFFUSE),
    "weyl": ("piston", DIFFUSE),
    "tread_bend": ("cosine_tread", COHERENT),
    "surface_wave": ("piston", DIFFUSE),
    "rod_bend": ("cosine_rod", COHERENT),
    "rod_axial": ("piston", COHERENT),
    "spheroidal": ("disk_piston", DIFFUSE),
    "table": ("panel", COHERENT),
    "bending": ("beam", COHERENT),
    "contact_compliance": ("disk_piston", COHERENT),
    # The porous pad has no coherent face at all; it stays a documented
    # fallback in both compilers.
    "compression": (None, DIFFUSE),
    "pad_shear": (None, DIFFUSE),
}

# Higher box panels are emitted as plate_<m><n>, so they share one row.
PLATE_PREFIX = "plate_"


def family_of(label: str) -> tuple[str | None, str]:
    """Resolve a mode label to its face kind and model class."""
    if label in FAMILIES:
        return FAMILIES[label]
    if label.startswith(PLATE_PREFIX):
        return FAMILIES["plate"]
    raise KeyError(f"unregistered body mode family: {label!r}")


def face_kinds() -> frozenset[str]:
    """Every face kind the coherent families build."""
    return frozenset(kind for kind, cls in FAMILIES.values()
                     if cls == COHERENT and kind is not None)
