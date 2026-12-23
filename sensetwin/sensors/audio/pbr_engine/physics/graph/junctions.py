"""Junction assembly: kinematic rows and spring/fluid energy blocks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contact_linear import contact_values, support_values
from .fluid import fluid_blocks, port_weight
from .numeric import accumulate, combine, energy
from .model import ComponentModel
from .mount_rows import SupportTrace, add_mounts
from .spec import AssemblySpec, ElementSpec, JunctionSpec, split_port_ref
from .tangential_contact import add_tangential_contact


@dataclass
class JunctionMatrices:
    """Additions and constraint rows contributed by one junction."""

    M: np.ndarray
    K: np.ndarray
    D: np.ndarray
    rows: list[np.ndarray] = field(default_factory=list)
    supports: list[SupportTrace] = field(default_factory=list)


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


def _frame_line_glue(junction: JunctionSpec,
                     context: JunctionContext) -> bool:
    return all(_port(ref, context)[1].kind == "frame_line"
               for ref in junction.ports)


def _glue(junction: JunctionSpec,
          context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    out = _empty(context.size)
    normalize = _frame_line_glue(junction, context)
    out.rows = [combine(maps[0], other, normalize=normalize).T
                for other in maps[1:]]
    return out


def _spring(junction: JunctionSpec,
            context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports[:2]]
    _require_channels(junction, maps)
    return JunctionMatrices(*energy(
        combine(*maps), junction.stiffness_n_m, junction.damping_ns_m))


def _fluid(junction: JunctionSpec,
           context: JunctionContext) -> JunctionMatrices:
    signs = junction.signs or (1.0,) * len(junction.ports)
    maps, weights = [], []
    for ref, sign in zip(junction.ports, signs):
        element, port = _port(ref, context)
        weight = port_weight(port, element)
        mapping = _global_map(ref, context)
        if mapping.shape[1] != 1:
            raise ValueError(
                f"junction {junction.id!r}: fluid ports need one channel"
            )
        maps.append(mapping)
        weights.append((sign, weight))
    direction = combine(*maps, weights=weights)
    mass, stiffness, damping = fluid_blocks(junction, context.size, direction)
    return JunctionMatrices(mass, stiffness, damping)


def _support(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    values = support_values(junction, context)
    return JunctionMatrices(*energy(mapping, *values))


def _line_length(ref: str, junction: JunctionSpec,
                 context: JunctionContext) -> float:
    _, port = _port(ref, context)
    if port.length_m is None:
        raise ValueError(
            f"junction {junction.id!r}: line port needs length_m"
        )
    return float(port.length_m)


def _line_blocks(junction, context, direction):
    weight = _line_length(junction.ports[0], junction, context)
    return JunctionMatrices(*energy(
        direction, junction.line_stiffness_n_m2,
        junction.line_damping_ns_m2, weight, direction.shape[1]))


def _line_support(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    mapping = _global_map(junction.ports[0], context)
    if mapping.shape[1] < 2:
        raise ValueError(
            f"junction {junction.id!r}: line_support needs sampled channels"
        )
    return _line_blocks(junction, context, mapping)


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
    return _line_blocks(junction, context, combine(*maps))


def _contact(junction: JunctionSpec,
             context: JunctionContext) -> JunctionMatrices:
    maps = [_global_map(ref, context) for ref in junction.ports]
    _require_channels(junction, maps)
    values = contact_values(junction, context)
    out = JunctionMatrices(*energy(combine(*maps), *values))
    add_tangential_contact(junction, context.components, context.offsets,
                           context.size, out)
    return out


def _ring_contact(junction: JunctionSpec,
                  context: JunctionContext) -> JunctionMatrices:
    """A sampled ring meeting one scalar face at total stiffness."""
    maps = [_global_map(ref, context) for ref in junction.ports]
    ring = max(maps, key=lambda mapping: mapping.shape[1])
    scalar = min(maps, key=lambda mapping: mapping.shape[1])
    channels = ring.shape[1]
    if channels < 2 or scalar.shape[1] != 1:
        raise ValueError(
            f"junction {junction.id!r}: ring_contact needs one ring and "
            "one scalar port"
        )
    direction = combine(ring, np.broadcast_to(scalar, ring.shape))
    return JunctionMatrices(*energy(
        direction, *contact_values(junction, context), divisor=channels))


_HANDLERS = {
    "glue": _glue,
    "spring": _spring,
    "fluid": _fluid,
    "support": _support,
    "line_support": _line_support,
    "line_contact": _line_contact,
    "contact": _contact,
    "ring_contact": _ring_contact,
}


def _normalized(spec):
    if isinstance(spec, AssemblySpec):
        from .physical import PhysicalGraph

        return PhysicalGraph(spec)
    return spec


def build_junctions(spec, components: list[ComponentModel],
                    offsets: dict[str, int]) -> JunctionMatrices:
    """Accumulate every junction's matrices and constraint rows."""
    elements = {element.id: element for element in spec.elements}
    total = sum(component.M.shape[0] for component in components)
    context = JunctionContext(
        {component.element_id: component for component in components},
        elements, offsets, total,
    )
    result = _empty(total)
    graph = _normalized(spec)
    for junction in graph.junctions:
        block = _HANDLERS[junction.kind](junction, context)
        accumulate(result, (block.M, block.K, block.D))
        result.rows.extend(block.rows)
    add_mounts(graph, context, result)
    return result
