"""Registry of element builders, one per assembly element kind."""
from __future__ import annotations

from .element_air import build_air
from .element_cap import build_cap
from .element_duct import build_duct
from .element_plate import build_plate
from .element_shell import build_shell
from .element_solid import build_solid
from .model import ComponentModel
from .spec import ElementSpec

_BUILDERS = {
    "plate": build_plate,
    "shell": build_shell,
    "cap": build_cap,
    "solid": build_solid,
    "air_volume": build_air,
    "duct": build_duct,
}


def build_component(spec: ElementSpec) -> ComponentModel:
    """Build one element's reduced component model."""
    try:
        builder = _BUILDERS[spec.kind]
    except KeyError:
        raise ValueError(f"Unknown element kind {spec.kind!r}") from None
    return builder(spec)
