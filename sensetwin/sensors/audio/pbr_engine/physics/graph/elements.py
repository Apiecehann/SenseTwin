"""Registry of element builders, one per assembly element kind."""
from __future__ import annotations

from .element_air import build_air
from .element_air_column import build_air_column
from .element_circular_plate import build_circular_plate
from .element_duct import build_duct
from .element_plate import build_plate
from .element_shell import build_shell
from .model import ComponentModel
from .spec import ElementSpec

_BUILDERS = {
    "plate": build_plate,
    "shell": build_shell,
    "air_volume": build_air,
    "duct": build_duct,
    "circular_plate": build_circular_plate,
    "air_column": build_air_column,
}


def build_component(spec: ElementSpec) -> ComponentModel:
    """Build one element's reduced component model."""
    try:
        builder = _BUILDERS[spec.kind]
    except KeyError:
        raise ValueError(f"Unknown element kind {spec.kind!r}") from None
    return builder(spec)
