"""Prepare one structural reduction and optionally a joint instrument."""

from dataclasses import dataclass, replace

from ..string_mesh import require
from .assemble import CompiledAssembly
from .cache import compile_assembly, compile_assembly_with_components
from .instrument import (
    BridgePort, CompiledInstrument, InstrumentGraph, compile_instrument,
    dry_body,
)
from .physical import DynamicContact, PhysicalGraph
from .pose import port_group_direction, port_group_normal
from .traction import channel_frame


@dataclass(frozen=True)
class CompiledPhysical:
    assembly: CompiledAssembly | None
    instrument: CompiledInstrument | None
    contacts: tuple[DynamicContact, ...]


def _spec(graph):
    spec = graph.structure
    refs = dict.fromkeys(spec.contact_ports)
    for pair in graph.contacts:
        refs.update(dict.fromkeys((pair.first, pair.second)))
    refs.update(dict.fromkeys(s.port for s in graph.saddles))
    if tuple(refs) == spec.contact_ports:
        return spec
    return replace(spec, contact_ports=tuple(refs))


def _key(graph):
    spec = _spec(graph)
    if graph.restraints:
        return PhysicalGraph(spec, graph.fixed, graph.restraints,
                             prescribed=graph.prescribed)
    return spec


def _structure(graph, cache):
    if graph.structure is None:
        return None
    require(not graph.bodies, "mixed structural and dry bodies")
    key = _key(graph)
    if cache is None:
        return compile_assembly(key)
    return compile_assembly_with_components(key, cache)


def _bridge(assembly, ref, port):
    frame = channel_frame(port_group_normal(port), port_group_direction(port))
    return BridgePort(ref, frame @ assembly.port_vectors[ref].T)


def _body(graph, assembly):
    if assembly is None:
        require(len(graph.bodies) == 1, "expected one dry body")
        body, = graph.bodies
        return body.body, body.ports
    ports = graph.ports
    names = dict.fromkeys(edge.port for edge in graph.saddles)
    bridges = tuple(_bridge(assembly, ref, ports[ref]) for ref in names)
    return dry_body(assembly), bridges


def _instrument(graph, assembly):
    if assembly is not None:
        require(not any(s.driven for s in assembly.reference.supports),
                "instrument cannot accept prescribed motion")
    require(len(graph.picks) == 1, "expected one pick")
    body, ports = _body(graph, assembly)
    loads = tuple(item.load for item in graph.loads)
    return compile_instrument(InstrumentGraph(
        body, graph.strings, ports, graph.saddles, graph.picks[0].pick, loads,
    ))


def compile_physical(graph: PhysicalGraph,
                     component_cache=None) -> CompiledPhysical:
    """Cache structural inputs only. Preserve the caller's acoustic states."""
    assembly = _structure(graph, component_cache)
    instrument = None
    if graph.strings or graph.bodies:
        instrument = _instrument(graph, assembly)
    return CompiledPhysical(assembly, instrument, graph.contacts)
