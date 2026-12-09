"""The legacy mode families and the face each one radiates from.

Every label a body compiler can emit is listed here exactly once with the
face kind it builds. The compiler tracks every listed mode's surface shape,
so the exact Rayleigh integral supplies both its pickup and its gain.
``test_body_family_coverage`` keeps the table in step with what the
compilers actually emit.
"""
from __future__ import annotations

COHERENT = "coherent"

# label -> face kind used by physics.faces
FAMILIES = {
    "plate": ("panel", COHERENT),
    "plate_11": ("panel", COHERENT),
    "cavity": ("panel", COHERENT),
    "frame": ("cosine_tread", COHERENT),
    "shell": ("wall", COHERENT),
    "axial_shell": ("wall", COHERENT),
    # A bowl's shell family radiates from the cap face of the same family:
    # the label names the family, the body shape picks the surface.
    "axisymmetric": ("cap", COHERENT),
    "floor": ("disk", COHERENT),
    "wall_junction": ("wall", COHERENT),
    "air_column": ("disk_piston", COHERENT),
    "support_heave": ("piston", COHERENT),
    "support_rock": ("tilt", COHERENT),
    "bend": ("block", COHERENT),
    "axial": ("piston_pair", COHERENT),
    "torsion": ("torsion", COHERENT),
    "weyl": ("block", COHERENT),
    "tread_bend": ("cosine_tread", COHERENT),
    "surface_wave": ("cosine_tread", COHERENT),
    "rod_bend": ("cosine_rod", COHERENT),
    "rod_axial": ("disk_pair", COHERENT),
    "spheroidal": ("sphere", COHERENT),
    "table": ("panel", COHERENT),
    "table_heave": ("piston", COHERENT),
    "table_rock": ("tilt", COHERENT),
    "bending": ("beam", COHERENT),
    "contact_compliance": ("disk_piston", COHERENT),
    "compression": ("piston", COHERENT),
    "pad_shear": ("piston", COHERENT),
}

# Higher box panels are emitted as plate_<m><n>, so they share one row.
PLATE_PREFIX = "plate_"

# The bench modes a resting body carries: the table's bending modes and the
# two rigid motions its legs give it. They are the table's loss and the
# table's drive, not the resting body's.
TABLE_LABELS = ("table", "table_heave", "table_rock")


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
