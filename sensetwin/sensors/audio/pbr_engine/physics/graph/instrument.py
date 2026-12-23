"""Resolve a connected instrument onto one dry modal body and string mesh."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..string_bridge import Load
from ..string_mesh import Body, String, array, check_mesh, require
from ..string_pick import Pick
from .assemble import CompiledAssembly
from .numeric import run
from .traction import (
    assembly_traction_frame,
    assembly_traction_map,
    rotate_traction_map,
)


def dry_body(assembly: CompiledAssembly) -> Body:
    """Remove the exterior resistance before attaching dynamic loads."""
    bank = assembly.bank
    resistance = bank.radiation_resistance
    require(resistance is not None, "missing radiation resistance")
    n = len(bank.frequency_hz)
    data = run(931, [2 * np.pi], 2*n, bank.frequency_hz, bank.loss_eta,
               resistance)
    return Body(data[:n], data[n:])


@dataclass(frozen=True)
class StringElement:
    """A named strand with a prescribed nut and one saddle."""

    name: str
    length_m: float
    kg_per_m: float
    preload_n: float
    axial_rigidity_n: float
    bending_nm2: float
    decay_per_s: float
    spans: int
    relaxation_s: float = 0.

    def on_bridge(self, trace):
        """Bind material properties to the chosen local velocity rows."""
        props = vars(self).copy()
        del props["name"]
        return String(bridge=trace, **props)


@dataclass(frozen=True)
class BridgePort:
    """Global xyz velocity rows over shared dry coordinates."""

    name: str
    trace: np.ndarray

    @classmethod
    def from_assembly(cls, assembly: CompiledAssembly, ref: str):
        mapping = assembly_traction_map(assembly, ref)
        frame = assembly_traction_frame(assembly, ref)
        return cls(ref, rotate_traction_map(mapping, frame).T)


@dataclass(frozen=True)
class Saddle:
    string: str
    port: str
    frame: np.ndarray  # rows are nut-to-saddle and two transverse axes


@dataclass(frozen=True)
class PickContact:
    string: str
    node: int
    radius_m: float
    stiffness_n_m: float
    friction: float
    slip_m_s: float
    progressive_m: float = 0.
    damping_s_m: float = 0.


@dataclass(frozen=True)
class InstrumentGraph:
    body: Body
    strings: tuple[StringElement, ...]
    ports: tuple[BridgePort, ...]
    saddles: tuple[Saddle, ...]
    pick: PickContact
    loads: tuple[Load, ...] = ()


@dataclass(frozen=True)
class StringCoordinates:
    """Drive index and absolute positions in the mesh displacement vector."""

    index: int
    interior: slice
    nut: int


@dataclass(frozen=True)
class CompiledInstrument:
    body: Body
    strings: tuple[String, ...]
    pick: Pick
    loads: tuple[Load, ...]
    coordinates: Mapping[str, StringCoordinates]


def _names(elements):
    names = {element.name for element in elements}
    require(len(names) == len(elements), "duplicate element name")
    for name in names:
        require(isinstance(name, str) and name.strip(), "empty name")
    return names


def _connections(graph):
    names = _names(graph.strings)
    ports = _names(graph.ports)
    links = {edge.string: edge for edge in graph.saddles}
    require(len(links) == len(graph.saddles), "duplicate saddle")
    require(names == links.keys(), "missing or unknown string at saddle")
    require({edge.port for edge in graph.saddles} == ports,
            "unknown or unused bridge port")
    require(graph.pick.string in names, "unknown picked string")
    require(type(graph.pick.node) is int, "invalid contact node")
    return links


def _strand(element, edge, traces):
    frame = array(edge.frame, (3, 3))
    trace = rotate_traction_map(traces[edge.port].T, frame, saddle=True).T
    return element.on_bridge(trace)


def _coordinates(start, ndof, elements):
    result = {}
    for index, element in enumerate(elements):
        end = start + 3 * (element.spans - 1)
        result[element.name] = StringCoordinates(
            index, slice(start, end), ndof + index,
        )
        start = end
    return MappingProxyType(result)


def validate_load_trace(load, modes):
    """Check the normal velocity rows against the dry mode basis."""
    require(np.ndim(load.trace) == 2, "invalid load trace")
    require(len(load.trace), "empty load trace")
    array(load.trace, (len(load.trace), modes))


def _loads(loads, modes):
    states = {id(load.state) for load in loads}
    require(len(states) == len(loads), "duplicate acoustic state")
    for load in loads:
        validate_load_trace(load, modes)
    return tuple(loads)


def compile_instrument(graph: InstrumentGraph) -> CompiledInstrument:
    """Keep declaration order for drives, independent of junction order."""
    links = _connections(graph)
    modes = np.size(graph.body.omega)
    require(modes, "missing body modes")
    traces = {p.name: array(p.trace, (3, modes)) for p in graph.ports}
    strings = tuple(_strand(s, links[s.name], traces) for s in graph.strings)
    *_, ndof = check_mesh(graph.body, strings)
    coordinates = _coordinates(modes, ndof, graph.strings)
    contact = vars(graph.pick).copy()
    contact["string"] = coordinates[graph.pick.string].index
    pick = Pick(**contact)
    pick.check(strings[pick.string].spans - 1)
    return CompiledInstrument(
        graph.body, strings, pick, _loads(graph.loads, modes), coordinates,
    )
