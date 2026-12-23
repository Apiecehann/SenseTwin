"""Validate identities, mechanical traces and dynamic interactions."""

import numpy as np

from ..string_mesh import array, require
from ..string_pick import Pick
from .instrument import validate_load_trace
from .pose import port_group_normal
from .spec import split_port_ref
from .validate_mounts import validate_mounts


def _unique(values, label):
    items = tuple(values)
    require(len(set(items)) == len(items), f"duplicate {label}")


def _name(value):
    require(isinstance(value, str) and value.strip(), "empty name")
    return value


def _owners(graph):
    yield "Fixed"
    yield "PrescribedMotion"
    yield from (e.id for e in graph.elements)
    yield from (b.id for b in graph.bodies)
    yield from (s.name for s in graph.strings)


def _connections(graph, mounts):
    yield from (m.edge.id for m in mounts)
    yield from (j.id for j in graph.junctions)
    yield from (f"saddle.{s.string}" for s in graph.saddles)
    yield from (p.id for p in graph.picks)
    yield from (c.id for c in graph.contacts)
    yield from (load.id for load in graph.loads)


def _structural_ports(graph):
    ports = {}
    for element in graph.elements:
        _add_ports(element, ports)
    return ports


def _add_ports(element, ports):
    for port in element.ports:
        require("." not in _name(port.id), "ambiguous port id")
        if element.kind not in {"air_volume", "air_column", "duct"}:
            ports[f"{element.id}.{port.id}"] = element.vector_traction


def _bridges(graph):
    return {p.name: p.trace for b in graph.bodies for p in b.ports}


def _port_names(graph, fixed):
    yield from graph.ports
    yield from (p.name for b in graph.bodies for p in b.ports)
    yield from (f"Fixed.{_name(a.id)}" for a in fixed.anchors)
    yield from (f"PrescribedMotion.{_name(a.id)}"
                for a in graph.prescribed.anchors)


def _modal_width(body):
    modes = np.size(body.body.omega)
    require(modes, "missing body modes")
    omega = array(body.body.omega, (modes,))
    decay = array(body.body.decay_per_s, (modes,))
    require((omega >= 0).all(), "negative body frequency")
    require((decay >= 0).all(), "negative body loss")
    for port in body.ports:
        trace = array(port.trace, (3, modes))
        require(trace.any(), "missing bridge participation")
    return modes


def _load(item, widths):
    require(item.body in widths, "unknown acoustic load owner")
    load = item.load
    require(load.state is not None, "missing acoustic state")
    validate_load_trace(load, widths[item.body])
    geometry = getattr(load.state, "modes", load.state)
    areas = getattr(geometry, "area_m2", None)
    if areas is not None:
        require(np.shape(areas) == (len(load.trace),),
                "load port count mismatch")


def _validate_loads(graph):
    widths = {b.id: _modal_width(b) for b in graph.bodies}
    _unique((id(b.body) for b in graph.bodies), "body state")
    _unique((id(item.load.state) for item in graph.loads), "acoustic state")
    for item in graph.loads:
        _load(item, widths)


def _strand(string, edge, vectors, bridges):
    frame = array(edge.frame, (3, 3))
    require(np.linalg.det(frame) > 0, "expected right-handed saddle")
    require(np.allclose(frame @ frame.T, np.eye(3), atol=1e-10, rtol=0),
            "saddle frame must be orthonormal")
    # Before structural reduction, validate on physical xyz velocities.
    trace = frame
    if edge.port in bridges:
        trace = frame @ bridges[edge.port]
    else:
        require(vectors.get(edge.port), "missing vector saddle port")
    string.on_bridge(trace).check(trace.shape[1])


def _pick(contact, strings):
    require(contact.string in strings, "unknown picked string")
    require(type(contact.node) is int, "invalid contact node")
    params = vars(contact) | {"string": 0}
    Pick(**params).check(strings[contact.string].spans - 1)


def _strings(graph, vectors):
    strings = {s.name: s for s in graph.strings}
    links = {s.string: s for s in graph.saddles}
    require(links.keys() == strings.keys(), "missing or unknown saddle")
    bridges = _bridges(graph)
    for name, string in strings.items():
        _strand(string, links[name], vectors, bridges)
    for item in graph.picks:
        _pick(item.pick, strings)


def _face(ports, ref):
    require(ref in ports, "unknown dynamic contact port")
    port = ports[ref]
    require(port.kind in {"point", "area"}, "contact needs point or area")
    return np.asarray(port_group_normal(port))


def _contact(ports, pair):
    a, b = pair
    left, right = _face(ports, a), _face(ports, b)
    require(split_port_ref(a)[0] != split_port_ref(b)[0],
            "self contact")
    require(np.allclose(left, -right, atol=1e-10, rtol=0),
            "contact requires opposing normals")


def _validate_contacts(graph, vectors):
    ports = {k: p for k, p in graph.ports.items() if k in vectors}
    pairs = [(c.first, c.second) for c in graph.contacts]
    bound = [j.ports for j in graph.junctions if j.kind == "contact"]
    _unique(map(frozenset, pairs + bound), "contact pair")
    for pair in pairs:
        _contact(ports, pair)


def _owners_for_edge(edge, vectors):
    if edge.kind not in {"fluid", "glue"}:
        require(all(p in vectors for p in edge.ports),
                "expected mechanical owner")


def _junctions(graph, vectors):
    ports = graph.ports
    for edge in graph.junctions:
        _unique(edge.ports, "junction endpoint")
        _owners_for_edge(edge, vectors)
        if edge.kind in {"spring", "glue", "line_contact"}:
            _mechanical(edge, ports)


def _pressure_interface(edge, kinds):
    """Open-pipe volume motion follows the adjacent area mean."""
    return edge.kind == "glue" and kinds == {"area", "volume"}


def _mechanical(edge, ports):
    kinds = {ports[p].kind for p in edge.ports}
    if _pressure_interface(edge, kinds):
        return
    require("volume" not in kinds, "expected mechanical port")
    sampled = kinds.intersection({"line", "ring"})
    if sampled:
        require(len(kinds) == 1, "incompatible sampled port kinds")
        counts = {ports[p].samples for p in edge.ports}
        require(len(counts) == 1, "incompatible sample counts")


def validate_physical(graph):
    """Check before reduction. The compiler checks rank and solver limits."""
    require(graph.elements or graph.bodies, "missing physical body")
    _unique(map(_name, _owners(graph)), "element")
    vectors = _structural_ports(graph)
    fixed, mounts = graph.supports()
    _unique((a.id for a in fixed.anchors + graph.prescribed.anchors),
            "port anchor")
    _unique(map(_name, _connections(graph, mounts)), "connection")
    _unique(map(_name, _port_names(graph, fixed)), "port")
    _junctions(graph, vectors)
    _validate_contacts(graph, vectors)
    validate_mounts(graph.anchors(fixed), mounts, graph.ports, vectors)
    _validate_loads(graph)
    _strings(graph, vectors)
