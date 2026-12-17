"""Scene-property validation for friction coefficients and their provenance."""
from __future__ import annotations

import math

from .contact_force import MeasuredContactPreload, MeasuredSupportPreload
from .contact_record import ContactRecord


def validate_observation_contact(obs) -> None:
    """Validate measured friction; leave authored resolution to evidence."""
    _validate_measured_preloads(obs)
    if obs.contact_mu is not None:
        allow_zero = not _requires_explicit_mu(obs)
        value = positive_contact_mu(
            obs.contact_mu, lambda: contact_context(obs),
            allow_zero=allow_zero)
        obs.contact_mu = value
        stated = getattr(obs, "contact_mu_source", "")
        obs.contact_mu_source = _restored_source(stated)
        return
    if _requires_explicit_mu(obs):
        raise ValueError(
            f"contact_mu is required for automatic/statistical friction; "
            f"{contact_context(obs)}"
        )


def _validate_measured_preloads(obs) -> None:
    _validate_contact_preloads(obs)
    _validate_support_preloads(obs)


def _validate_contact_preloads(obs) -> None:
    for preload in getattr(obs, "group_preloads", ()):
        if isinstance(preload, MeasuredContactPreload):
            _positive_preload(preload.normal_force_n, preload.port_a,
                              preload.port_b)


def _validate_support_preloads(obs) -> None:
    for preload in getattr(obs, "group_support_preloads", ()):
        if isinstance(preload, MeasuredSupportPreload):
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
    value = getattr(obs, "contact_mu", None)
    context = (lambda: _source_context(source) if source is not None
               else contact_context(obs))
    return positive_contact_mu(value, context)


def _restored_source(value) -> str:
    if value == "legacy_default" or (
            isinstance(value, str) and value.startswith("material_prior[")):
        return value
    return "observation"


def _requires_explicit_mu(obs) -> bool:
    return bool(getattr(obs, "friction_sources", ())
                or getattr(obs, "group_auto_measured", False))


def positive_contact_mu(value, context: str, *, allow_zero=False) -> float:
    number = _coerce_contact_mu(value, context)
    if not math.isfinite(number) or _invalid_mu(number, allow_zero):
        raise ValueError(_mu_error(value, context, allow_zero))
    return number


def _coerce_contact_mu(value, context) -> float:
    _require_mu_value(value, context)
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(_mu_error(value, context, False)) from error


def _require_mu_value(value, context) -> None:
    if value is None:
        raise ValueError(f"contact_mu is required; {_context_text(context)}")
    if isinstance(value, bool):
        raise ValueError(_mu_error(value, context, False))


def _invalid_mu(value: float, allow_zero: bool) -> bool:
    return value < 0.0 if allow_zero else value <= 0.0


def _mu_error(value, context, allow_zero: bool) -> str:
    rule = "non-negative" if allow_zero else "positive"
    return (f"contact_mu must be finite and {rule}; got {value!r}; "
            f"{_context_text(context)}")


def _context_text(context) -> str:
    return context() if callable(context) else context


def authored_contact_materials(obs):
    references = _authored_references(obs, include_events=False)
    if references:
        return tuple(_port_material(obs, port) for port in references)
    objects = tuple(getattr(obs, "group_objects", ()))
    if objects:
        materials = tuple(_object_materials(member) for member in objects)
        return tuple(item for item in materials if item)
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
                 if isinstance(hold, ContactRecord)
                 for port in (hold.port_a, hold.port_b))


def _preload_references(obs):
    return tuple(port for preload in getattr(obs, "group_preloads", ())
                 if isinstance(preload, MeasuredContactPreload)
                 for port in (preload.port_a, preload.port_b))


def _event_references(obs):
    return tuple(port for event in getattr(obs, "events", ())
                 if isinstance(getattr(event, "contact", None), ContactRecord)
                 for port in (event.contact.port_a, event.contact.port_b))


def _object_materials(member):
    elements = getattr(getattr(member, "spec", None), "elements", ())
    return tuple(
        (getattr(member, "id", ""), "", getattr(element, "material", ""))
        for element in elements
    )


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
        if getattr(member, "id", None) == member_id:
            return member
    raise ValueError(
        f"object {member_id!r}, port {reference!r}: unknown friction member"
    )


def _element(member, element_id, reference):
    elements = getattr(getattr(member, "spec", None), "elements", ())
    for element in elements:
        if element.id == element_id:
            return element
    member_id = reference.partition(".")[0]
    raise ValueError(
        f"object {getattr(member, 'id', member_id)!r}, port {reference!r}: "
        f"unknown element "
        f"{element_id!r}"
    )


def contact_context(obs) -> str:
    sources = getattr(obs, "friction_sources", ())
    if sources:
        return "; ".join(_source_context(source) for source in sources)
    references = _authored_references(obs)
    if references:
        return "; ".join(
            _reference_context(obs, reference) for reference in references
        )
    return _object_context(obs)


def _object_context(obs) -> str:
    objects = tuple(getattr(obs, "group_objects", ()))
    if objects:
        return "; ".join(
            f"object {getattr(member, 'id', '')!r}, "
            f"material {getattr(element, 'material', '')!r}"
            for member in objects
            for element in getattr(getattr(member, "spec", None),
                                   "elements", ())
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
