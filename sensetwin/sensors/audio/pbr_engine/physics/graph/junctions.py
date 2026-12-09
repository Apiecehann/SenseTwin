"""Junction assembly: kinematic rows and spring/fluid energy blocks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...core.constants import C_AIR, RHO_AIR
from .contact_profile import ContactProfile
from .model import ComponentModel
from .spec import AssemblySpec, ElementSpec, JunctionSpec, split_port_ref


@dataclass
class JunctionMatrices:
    """Additions and constraint rows contributed by one junction."""

    M: np.ndarray
    K: np.ndarray
    D: np.ndarray
    rows: list[np.ndarray] = field(default_factory=list)


@dataclass(frozen=True)
class JunctionContext:
    components: dict[str, ComponentModel]
    elements: dict[str, ElementSpec]
    offsets: dict[str, int]
    size: int


def _empty(size: int) -> JunctionMatrices:
    zero = np.zeros((size, size))
    return JunctionMatrices(zero, zero.copy(), zero.copy())


def _global_map(ref: str, context: JunctionContext) -> np.ndarray:
    element_id, port_id = split_port_ref(ref)
    try:
        block = context.components[element_id].port_maps[port_id]
    except KeyError:
        raise ValueError(f"Missing port map for {ref!r}") from None
    start = context.offsets[element_id]
    mapping = np.zeros((context.size, block.shape[1]))
    mapping[start:start + block.shape[0]] = block
    return mapping


def _require_channels(junction: JunctionSpec,
                      maps: list[np.ndarray]) -> int:
    channels = maps[0].shape[1]
    if any(mapping.shape[1] != channels for mapping in maps):
        raise ValueError(
            f"junction {junction.id!r}: port channel counts differ"
        )
    return channels


def _glue(junction: JunctionSpec,
          context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    out = _empty(context.size)
    out.rows = [(maps[0] - other).T for other in maps[1:]]
    return out


def _ground(junction: JunctionSpec,
            context: JunctionContext) -> JunctionMatrices:
    out = _empty(context.size)
    out.rows = [_global_map(junction.ports[0], context).T]
    return out


def _spring(junction: JunctionSpec,
            context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports[:2]]
    _require_channels(junction, maps)
    direction = maps[0] - maps[1]
    out = _empty(context.size)
    if junction.stiffness_n_m:
        out.K = junction.stiffness_n_m * (direction @ direction.T)
    if junction.damping_ns_m:
        out.D = junction.damping_ns_m * (direction @ direction.T)
    return out


def _port_weight(port, element: ElementSpec) -> float:
    if port.kind not in {"area", "volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} must be an area or volume port"
        )
    if port.area_m2 is not None:
        return float(port.area_m2)
    if port.kind == "volume":
        return 1.0
    if element.kind == "plate":
        return float(element.dims_m[0] * element.dims_m[1])
    if element.kind == "air_volume":
        return float(element.dims_m[0] * element.dims_m[1])
    raise ValueError(f"Port {element.id}.{port.id} needs an explicit area_m2")


def _fluid(junction: JunctionSpec,
           context: JunctionContext) -> JunctionMatrices:
    signs = junction.signs or (1.0,) * len(junction.ports)
    direction = np.zeros((context.size, 1))
    for ref, sign in zip(junction.ports, signs):
        element_id, port_id = split_port_ref(ref)
        element = context.elements[element_id]
        port = next(p for p in element.ports if p.id == port_id)
        weight = _port_weight(port, element)
        mapping = _global_map(ref, context)
        if mapping.shape[1] != 1:
            raise ValueError(
                f"junction {junction.id!r}: fluid ports need one channel"
            )
        direction += sign * weight * mapping
    out = _empty(context.size)
    compliance = RHO_AIR * C_AIR ** 2 / junction.volume_m3
    direction_product = direction @ direction.T
    out.K = compliance * direction_product
    if junction.inertance_kg_m4:
        out.M = junction.inertance_kg_m4 * direction_product
    if junction.damping_ns_m:
        out.D = junction.damping_ns_m * direction_product
    return out


def _support(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    product = mapping @ mapping.T
    out = _empty(context.size)
    if junction.stiffness_n_m:
        out.K = junction.stiffness_n_m * product
    if junction.damping_ns_m:
        out.D = junction.damping_ns_m * product
    return out


def _line_weight(junction: JunctionSpec, context: JunctionContext,
                 channels: int) -> float:
    element_id, port_id = split_port_ref(junction.ports[0])
    element = context.elements[element_id]
    port = next(p for p in element.ports if p.id == port_id)
    if port.length_m is None:
        raise ValueError(
            f"junction {junction.id!r}: line port needs length_m"
        )
    return float(port.length_m) / channels


def _line_support(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    if mapping.shape[1] < 2:
        raise ValueError(
            f"junction {junction.id!r}: line_support needs sampled channels"
        )
    weight = _line_weight(junction, context, mapping.shape[1])
    product = weight * (mapping @ mapping.T)
    out = _empty(context.size)
    if junction.line_stiffness_n_m2:
        out.K = junction.line_stiffness_n_m2 * product
    if junction.line_damping_ns_m2:
        out.D = junction.line_damping_ns_m2 * product
    return out


def _series_modulus(context: JunctionContext,
                    junction: JunctionSpec) -> float:
    inverse = 0.0
    for ref in junction.ports:
        element_id, _ = split_port_ref(ref)
        material = context.components[element_id].material
        if material is None:
            raise ValueError(
                f"junction {junction.id!r}: contact needs a solid element"
            )
        inverse += (1.0 - material.poisson ** 2) / material.contact_modulus_pa
    return 1.0 / inverse


def _contact_stiffness(profile: ContactProfile,
                       context: JunctionContext,
                       junction: JunctionSpec) -> float:
    modulus = (profile.effective_modulus_pa
               or _series_modulus(context, junction))
    hertz = 4.0 / 3.0 * modulus * np.sqrt(profile.radius_m)
    indentation = (profile.load_n / hertz) ** (2.0 / 3.0)
    return 1.5 * hertz * np.sqrt(indentation)


def _contact_mass(context: JunctionContext,
                  junction: JunctionSpec) -> float:
    masses = [
        context.components[split_port_ref(ref)[0]].total_mass_kg
        for ref in junction.ports
    ]
    return masses[0] * masses[1] / (masses[0] + masses[1])


def _profile_stiffness(junction: JunctionSpec, context: JunctionContext,
                       profile: ContactProfile) -> float:
    if junction.stiffness_n_m is not None:
        return junction.stiffness_n_m
    return _contact_stiffness(profile, context, junction)


def _profile_damping(junction: JunctionSpec, context: JunctionContext,
                     profile: ContactProfile, stiffness: float) -> float:
    if junction.damping_ns_m is not None:
        return junction.damping_ns_m
    return (2.0 * profile.damping_ratio
            * np.sqrt(stiffness * _contact_mass(context, junction)))


def _contact_values(junction: JunctionSpec,
                    context: JunctionContext) -> tuple[float, float]:
    profile = junction.contact_profile
    if profile is None:
        if junction.stiffness_n_m is None:
            raise ValueError(
                f"junction {junction.id!r}: contact needs a stiffness"
            )
        return junction.stiffness_n_m, junction.damping_ns_m or 0.0
    stiffness = _profile_stiffness(junction, context, profile)
    damping = _profile_damping(junction, context, profile, stiffness)
    return stiffness, damping


def _contact(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    direction = maps[0] - maps[1]
    product = direction @ direction.T
    stiffness, damping = _contact_values(junction, context)
    out = _empty(context.size)
    if stiffness:
        out.K = stiffness * product
    if damping:
        out.D = damping * product
    return out


_HANDLERS = {
    "glue": _glue,
    "ground": _ground,
    "spring": _spring,
    "fluid": _fluid,
    "support": _support,
    "line_support": _line_support,
    "contact": _contact,
}


def build_junctions(spec: AssemblySpec, components: list[ComponentModel],
                    offsets: dict[str, int]) -> JunctionMatrices:
    """Accumulate every junction's matrices and constraint rows."""
    elements = {element.id: element for element in spec.elements}
    total = sum(component.M.shape[0] for component in components)
    context = JunctionContext(
        {component.element_id: component for component in components},
        elements, offsets, total,
    )
    total_M = np.zeros((total, total))
    total_K = np.zeros((total, total))
    total_D = np.zeros((total, total))
    rows: list[np.ndarray] = []
    for junction in spec.junctions:
        block = _HANDLERS[junction.kind](junction, context)
        total_M += block.M
        total_K += block.K
        total_D += block.D
        rows.extend(block.rows)
    return JunctionMatrices(total_M, total_K, total_D, rows)
