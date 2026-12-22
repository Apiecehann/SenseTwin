"""Resolve authored scene friction before any render or physics fallback."""
from __future__ import annotations

from ..core.numeric import numeric


from ..core.observation_validation import (
    authored_contact_materials,
    contact_context,
    positive_contact_mu,
    validate_observation_contact,
)
from ..material.si.catalog import resolve_si_material


def resolve_observation_contact(obs) -> float:
    """Validate explicit friction or resolve authored material provenance."""
    validate_observation_contact(obs)
    if obs.contact_mu is not None:
        return float(obs.contact_mu)
    materials = authored_contact_materials(obs)
    if not materials:
        raise ValueError(
            "contact_mu cannot be resolved from authored materials; "
            f"{contact_context(obs)}"
        )
    value = _material_mu(materials)
    obs.contact_mu = value
    obs.contact_mu_source = _material_source(materials)
    return value


def _material_mu(materials) -> float:
    values = []
    for object_id, port, material in materials:
        try:
            prior = resolve_si_material(material)
        except (KeyError, AttributeError, TypeError) as error:
            raise ValueError(
                f"object {object_id!r}, port {port!r}, material {material!r}: "
                "cannot resolve friction coefficient"
            ) from error
        values.append(positive_contact_mu(
            prior.mu_dynamic,
            f"object {object_id!r}, port {port!r}, material {material!r}",
        ))
    return float(numeric(628, [1.], values, 1)[0])


def _material_source(materials) -> str:
    names = ",".join(material for _, _, material in materials)
    return f"material_prior[{names}]"
