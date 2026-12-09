"""Which environment a compiled face radiates into.

The body compiler knows the role of every face it builds, so the environment
is stated by the body that owns the face rather than inferred afterwards from
geometry: a panel that encloses the body's own cavity radiates outward only,
and the scene's tabletop carries open air on both faces.

The tabletop is the one resting face this engine can state, because every task
runs on the same table: the simulator's collider is 1.20 by 0.80 by 0.05 m and
its legs carry the load, so the top's underside is air. A body's own contact
face stays unstated: a contact patch covers part of the face, so its
environment is a fraction between an image and open air, and no observation
carries that fraction.
"""
from __future__ import annotations

from ..sided_kernel import CAVITY, BackSide


def enclosed_face(thickness_m: float) -> BackSide:
    """A face whose back is the body's own cavity, so only the front radiates."""
    return BackSide(float(thickness_m), CAVITY)


def stated_face(geom) -> BackSide | None:
    """The back side a body states for its panels, or None when unstated."""
    if not geom.environment:
        return None
    return BackSide(float(geom.dims_m[2]), geom.environment)
