"""Junction assembly: kinematic rows and spring/fluid energy blocks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...core.constants import C_AIR, RHO_AIR
from .contact_linear import contact_values, support_values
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


def _port(ref: str, context: JunctionContext):
    element_id, port_id = split_port_ref(ref)
    element = context.elements[element_id]
    port = next(port for port in element.ports if port.id == port_id)
    return element, port


def _require_channels(junction: JunctionSpec,
                      maps: list[np.ndarray]) -> int:
    channels = maps[0].shape[1]
    if any(mapping.shape[1] != channels for mapping in maps):
        raise ValueError(
            f"junction {junction.id!r}: port channel counts differ"
        )
    return channels


def _normalized_rows(rows):
    normalized = []
    for row in rows:
        norm = np.linalg.norm(row)
        normalized.append(row / norm if norm > 0.0 else row)
    return normalized


def _frame_line_glue(junction: JunctionSpec, context: JunctionContext) -> bool:
    return all(_port(ref, context)[1].kind == "frame_line"
               for ref in junction.ports)


def _glue(junction: JunctionSpec,
          context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    out = _empty(context.size)
    rows = [(maps[0] - other).T for other in maps[1:]]
    out.rows = rows
    if _frame_line_glue(junction, context):
        out.rows = _normalized_rows(rows)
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
    return _default_port_weight(port, element)


def _default_port_weight(port, element: ElementSpec) -> float:
    if port.kind == "volume":
        return 1.0
    if element.kind not in {"plate", "air_volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} needs an explicit area_m2"
        )
    return float(element.dims_m[0] * element.dims_m[1])


def _fluid(junction: JunctionSpec,
           context: JunctionContext) -> JunctionMatrices:
    signs = junction.signs or (1.0,) * len(junction.ports)
    direction = np.zeros((context.size, 1))
    for ref, sign in zip(junction.ports, signs):
        element, port = _port(ref, context)
        weight = _port_weight(port, element)
        mapping = _global_map(ref, context)
        if mapping.shape[1] != 1:
            raise ValueError(
                f"junction {junction.id!r}: fluid ports need one channel"
            )
        direction += sign * weight * mapping
    return _fluid_matrices(junction, context, direction)


def _fluid_matrices(junction: JunctionSpec, context: JunctionContext,
                    direction: np.ndarray) -> JunctionMatrices:
    out = _empty(context.size)
    compliance = RHO_AIR * C_AIR ** 2 / junction.volume_m3
    direction_product = direction @ direction.T
    out.K = compliance * direction_product
    if junction.inertance_kg_m4:
        out.M = junction.inertance_kg_m4 * direction_product
    if junction.damping_ns_m:
        out.D = junction.damping_ns_m * direction_product
    return out


def _product_matrices(context: JunctionContext, product: np.ndarray,
                      stiffness: float | None,
                      damping: float | None) -> JunctionMatrices:
    out = _empty(context.size)
    if stiffness:
        out.K = stiffness * product
    if damping:
        out.D = damping * product
    return out


def _support(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    product = mapping @ mapping.T
    stiffness, damping = support_values(junction, context)
    return _product_matrices(context, product, stiffness, damping)


def _line_length(ref: str, junction: JunctionSpec,
                 context: JunctionContext) -> float:
    _, port = _port(ref, context)
    if port.length_m is None:
        raise ValueError(
            f"junction {junction.id!r}: line port needs length_m"
        )
    return float(port.length_m)


def _line_weight(junction: JunctionSpec, context: JunctionContext,
                 channels: int) -> float:
    return _line_length(junction.ports[0], junction, context) / channels


def _line_support(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    if mapping.shape[1] < 2:
        raise ValueError(
            f"junction {junction.id!r}: line_support needs sampled channels"
        )
    weight = _line_weight(junction, context, mapping.shape[1])
    product = weight * (mapping @ mapping.T)
    return _product_matrices(
        context, product, junction.line_stiffness_n_m2,
        junction.line_damping_ns_m2,
    )


def _check_line_lengths(junction: JunctionSpec,
                        context: JunctionContext) -> None:
    """Both line ports state one length for one relative motion."""
    lengths = [_line_length(ref, junction, context) for ref in junction.ports]
    if abs(lengths[0] - lengths[1]) > 1.0e-12:
        raise ValueError(
            f"junction {junction.id!r}: line ports need one length"
        )


def _line_contact(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    """A two-ended line spring: the relative motion of two sampled lines."""
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    _check_line_lengths(junction, context)
    if maps[0].shape[1] < 2:
        raise ValueError(
            f"junction {junction.id!r}: line_contact needs sampled channels"
        )
    weight = _line_weight(junction, context, maps[0].shape[1])
    direction = maps[0] - maps[1]
    product = weight * (direction @ direction.T)
    return _product_matrices(
        context, product, junction.line_stiffness_n_m2,
        junction.line_damping_ns_m2,
    )


def _contact(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    direction = maps[0] - maps[1]
    product = direction @ direction.T
    stiffness, damping = contact_values(junction, context)
    return _product_matrices(context, product, stiffness, damping)


def _ring_contact(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    """A sampled ring meeting one scalar face at the pair's total stiffness."""
    maps = [_global_map(ref, context) for ref in junction.ports]
    ring = max(maps, key=lambda mapping: mapping.shape[1])
    scalar = min(maps, key=lambda mapping: mapping.shape[1])
    channels = ring.shape[1]
    if channels < 2 or scalar.shape[1] != 1:
        raise ValueError(
            f"junction {junction.id!r}: ring_contact needs one ring and "
            "one scalar port"
        )
    direction = ring - scalar
    product = direction @ direction.T / channels
    stiffness, damping = contact_values(junction, context)
    return _product_matrices(context, product, stiffness, damping)


_HANDLERS = {
    "glue": _glue,
    "ground": _ground,
    "spring": _spring,
    "fluid": _fluid,
    "support": _support,
    "line_support": _line_support,
    "line_contact": _line_contact,
    "contact": _contact,
    "ring_contact": _ring_contact,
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
