"""Registry of element builders, one per assembly element kind."""
from __future__ import annotations

from .element_air import build_air
from .element_air_column import build_air_column
from .element_beam import build_beam
from .element_cap import build_cap
from .element_duct import build_duct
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
}


def build_component(spec: ElementSpec) -> ComponentModel:
    """Build one element's reduced component model."""
    try:
        builder = _BUILDERS[spec.kind]
    except KeyError:
        raise ValueError(f"Unknown element kind {spec.kind!r}") from None
    return builder(spec)
