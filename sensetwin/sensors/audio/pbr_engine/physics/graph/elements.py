"""Registry of element builders, one per assembly element kind."""
from __future__ import annotations

from .element_air import build_air
from .element_air_column import build_air_column
from .element_beam import build_beam
from .element_cap import build_cap
from .element_duct import build_duct
from .element_frame import build_frame
from .element_frame3d import build_frame3d
from .element_layer import build_layer
from .element_plate import build_plate
from .element_porous import build_porous
from .element_rod import build_rod
from .element_shell import build_shell
from .element_solid import build_solid
from .element_thick_plate import build_thick_plate
from .element_wall import build_wall
from .model import ComponentModel
from .spec import ElementSpec

_BUILDERS = {
    "plate": build_plate,
    "shell": build_shell,
    "cap": build_cap,
    "solid": build_solid,
    "rod": build_rod,
    "beam": build_beam,
    "thick_plate": build_thick_plate,
    "porous": build_porous,
    "layer": build_layer,
    "wall": build_wall,
    "air_volume": build_air,
    "air_column": build_air_column,
    "duct": build_duct,
    "frame": build_frame,
    "frame3d": build_frame3d,
}

# The builders that can add a coordinate for a port a junction names.
_NAMED_BUILDERS = {"plate": build_plate}


def build_component(spec: ElementSpec,
                    named: frozenset[str] = frozenset()) -> ComponentModel:
    """Build one element's reduced component model.

    ``named`` is the set of the element's ports some junction names. Only a
    builder that can carry a boundary coordinate reads it, so an element
    nobody binds compiles exactly as it did.
    """
    try:
        builder = _BUILDERS[spec.kind]
    except KeyError:
        raise ValueError(f"Unknown element kind {spec.kind!r}") from None
    if named and spec.kind in _NAMED_BUILDERS:
        component = _NAMED_BUILDERS[spec.kind](spec, named)
    else:
        component = builder(spec)
    from ..aperture_pose import pose_component

    return pose_component(spec, component)
