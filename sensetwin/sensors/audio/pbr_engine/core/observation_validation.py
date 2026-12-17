"""Scene-property validation for friction coefficients and their provenance."""
from __future__ import annotations

import math

from ..material.si.catalog import resolve_si_material

UNSET_CONTACT_MU = object()


def validate_observation_contact(obs) -> None:
    """Resolve authored friction; require explicit measured friction."""
    _validate_measured_preloads(obs)
    if obs.contact_mu is not UNSET_CONTACT_MU:
        value = _positive_mu(obs.contact_mu, lambda: _context(obs))
        obs.contact_mu = value
        stated = getattr(obs, "contact_mu_source", "")
        obs.contact_mu_source = _restored_source(stated)
        return
    if _requires_explicit_mu(obs):
        raise ValueError(
            f"contact_mu is required for automatic/statistical friction; "
            f"{_context(obs)}"
        )
    materials = _authored_materials(obs)
    if materials:
        value = _material_mu(materials)
        obs.contact_mu = value
        obs.contact_mu_source = _material_source(materials)
        return
    raise ValueError(
        "contact_mu cannot be resolved from authored materials; "
        f"{_context(obs)}"
    )


def _validate_measured_preloads(obs) -> None:
    for preload in getattr(obs, "group_preloads", ()):
        _positive_preload(preload.normal_force_n, preload.port_a,
                          preload.port_b)
    for preload in getattr(obs, "group_support_preloads", ()):
        _positive_preload(preload.normal_force_n, preload.port, "")


def _positive_preload(value, port_a, port_b) -> None:
    try:
        finite = math.isfinite(value)
    except TypeError as error:
        raise ValueError(
            f"Measured preload must be finite and positive; object/port "
            f"{port_a!r}/{port_b!r}"
        ) from error
    if not finite or value <= 0.0:
        raise ValueError(
            f"Measured preload must be finite and positive; object/port "
            f"{port_a!r}/{port_b!r}; got {value!r}"
        )


def require_contact_mu(obs, *, source=None) -> float:
    """Require an already resolved, finite positive scene friction value."""
    value = getattr(obs, "contact_mu", UNSET_CONTACT_MU)
    context = (lambda: _source_context(source) if source is not None
               else _context(obs))
    return _positive_mu(value, context)


def _restored_source(value) -> str:
    if value == "legacy_default" or (
            isinstance(value, str) and value.startswith("material_prior[")):
        return value
    return "observation"


def _requires_explicit_mu(obs) -> bool:
    return bool(getattr(obs, "friction_sources", ())
                or getattr(obs, "group_auto_measured", False))


def _positive_mu(value, context: str) -> float:
    if value is UNSET_CONTACT_MU or value is None:
        raise ValueError(f"contact_mu is required; {_context_text(context)}")
    if isinstance(value, bool):
        raise ValueError(
            f"contact_mu must be finite and positive; got {value!r}; "
            f"{_context_text(context)}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"contact_mu must be finite and positive; got {value!r}; "
            f"{_context_text(context)}"
        ) from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(
            f"contact_mu must be finite and positive; got {value!r}; "
            f"{_context_text(context)}"
        )
    return number


def _context_text(context) -> str:
    return context() if callable(context) else context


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
        values.append(_positive_mu(
            prior.mu_dynamic,
            f"object {object_id!r}, port {port!r}, material {material!r}",
        ))
    return math.sqrt(math.prod(values))


def _material_source(materials) -> str:
    names = ",".join(material for _, _, material in materials)
    return f"material_prior[{names}]"


def _authored_materials(obs):
    references = _authored_references(obs, include_events=False)
    if references:
        return tuple(_port_material(obs, port) for port in references)
    objects = tuple(getattr(obs, "group_objects", ()))
    if objects:
        return tuple(
            (member.id, "", element.material)
            for member in objects for element in member.spec.elements
        )
    return tuple(
        (role, "", getattr(obs, f"{role}_material"))
        for role in ("primary", "secondary")
        if getattr(obs, f"{role}_material", "")
    )


def _authored_references(obs, *, include_events=True):
    references = []
    references.extend(_source_references(obs))
    references.extend(_hold_references(obs))
    references.extend(_preload_references(obs))
    if include_events:
        references.extend(_event_references(obs))
    references.extend(support.port
                      for support in getattr(obs, "group_supports", ()))
    return tuple(dict.fromkeys(reference for reference in references
                               if reference))


def _source_references(obs):
    return tuple(port for source in getattr(obs, "friction_sources", ())
                 for port in (source.port_a, source.port_b))


def _hold_references(obs):
    return tuple(port for hold in getattr(obs, "group_holds", ())
                 for port in (hold.port_a, hold.port_b))


def _preload_references(obs):
    return tuple(port for preload in getattr(obs, "group_preloads", ())
                 for port in (preload.port_a, preload.port_b))


def _event_references(obs):
    return tuple(port for event in getattr(obs, "events", ())
                 if event.contact is not None
                 for port in (event.contact.port_a, event.contact.port_b))


def _port_material(obs, reference):
    member_id, _, remainder = reference.partition(".")
    element_id, _, port_id = remainder.rpartition(".")
    member = _member(obs, member_id, reference)
    element = _element(member, element_id, reference)
    if port_id not in {port.id for port in element.ports}:
        raise ValueError(
            f"object {member_id!r}, port {reference!r}: unknown port"
        )
    material = getattr(element, "material", None)
    if not isinstance(material, str) or not material.strip():
        raise ValueError(
            f"object {member_id!r}, port {reference!r}: material is required"
        )
    return member_id, reference, material


def _member(obs, member_id, reference):
    for member in getattr(obs, "group_objects", ()):
        if member.id == member_id:
            return member
    raise ValueError(
        f"object {member_id!r}, port {reference!r}: unknown friction member"
    )


def _element(member, element_id, reference):
    for element in member.spec.elements:
        if element.id == element_id:
            return element
    raise ValueError(
        f"object {member.id!r}, port {reference!r}: unknown element "
        f"{element_id!r}"
    )


def _context(obs) -> str:
    sources = getattr(obs, "friction_sources", ())
    if sources:
        return "; ".join(_source_context(source) for source in sources)
    references = _authored_references(obs)
    if references:
        return "; ".join(
            _reference_context(obs, reference) for reference in references
        )
    objects = tuple(getattr(obs, "group_objects", ()))
    if objects:
        return "; ".join(
            f"object {member.id!r}, material {element.material!r}"
            for member in objects for element in member.spec.elements
        )
    primary = getattr(obs, "primary_material", "")
    secondary = getattr(obs, "secondary_material", "")
    return (f"object 'primary', material {primary!r}; "
            f"object 'secondary', material {secondary!r}")


def _reference_context(obs, reference) -> str:
    try:
        object_id, port, material = _port_material(obs, reference)
    except ValueError:
        return f"object {reference.partition('.')[0]!r}, port {reference!r}"
    return (f"object {object_id!r}, port {port!r}, material {material!r}")


def _source_context(source) -> str:
    return (
        f"source {source.source_id!r}, object {source.member_a!r}, "
        f"port {source.port_a!r}, material {source.material_a!r}; "
        f"object {source.member_b!r}, port {source.port_b!r}, "
        f"material {source.material_b!r}"
    )
