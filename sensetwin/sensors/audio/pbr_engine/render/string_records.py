"""Flat NPZ records for compiled wires and named instrument graphs."""

from dataclasses import fields

import numpy as np

from ..physics.graph.instrument import (
    BridgePort, InstrumentGraph, PickContact, Saddle, StringElement,
    compile_instrument,
)
from ..physics.string_mesh import String, require
from ..physics.string_pick import Pick

ALGORITHM = "compiled-port-response-v1"
PRECISION = "strict-fp64"


def _put(data, prefix, record):
    for field in fields(record):
        data[prefix + field.name] = getattr(record, field.name)


def _group(data, prefix, records):
    data[prefix + "count"] = len(records)
    for i, record in enumerate(records):
        _put(data, f"{prefix}{i}.", record)


def _scalar(data, key):
    value = data.pop(key)
    require(value.ndim == 0, f"expected scalar {key}")
    return value.item()


def _integer(data, key):
    value = _scalar(data, key)
    require(type(value) is int, f"expected integer {key}")
    return value


def _indices(data, key):
    n = _integer(data, key)
    require(0 <= n <= len(data), f"invalid count {key}")
    return range(n)


def _field(data, prefix, field):
    key = prefix + field.name
    if field.type is np.ndarray:
        return data.pop(key)
    if field.type is int:
        return _integer(data, key)
    return _scalar(data, key)


def _record(data, prefix, cls):
    return cls(**{f.name: _field(data, prefix, f) for f in fields(cls)})


def _records(data, prefix, cls):
    rows = _indices(data, prefix + "count")
    return [_record(data, f"{prefix}{i}.", cls) for i in rows]


def put_wires(data, strings, pick, graph):
    data.update(algorithm=ALGORITHM, precision=PRECISION, backend="cpu",
                declaration="compiled" if graph is None else "graph")
    if graph is None:
        _put(data, "pick.", pick)
        _group(data, "string.", strings)
        return
    _put(data, "pick.", graph.pick)
    _group(data, "string.", graph.strings)
    _group(data, "bridge.", graph.ports)
    _group(data, "saddle.", graph.saddles)


def wires(data, body, loads):
    require(_scalar(data, "algorithm") == ALGORITHM, "unknown solver")
    require(_scalar(data, "precision") == PRECISION, "unknown precision")
    require(_scalar(data, "backend") == "cpu", "unknown backend")
    kind = _scalar(data, "declaration")
    if kind == "compiled":
        strings = _records(data, "string.", String)
        return strings, _record(data, "pick.", Pick), None
    require(kind == "graph", "unknown declaration")
    graph = InstrumentGraph(
        body, tuple(_records(data, "string.", StringElement)),
        tuple(_records(data, "bridge.", BridgePort)),
        tuple(_records(data, "saddle.", Saddle)),
        _record(data, "pick.", PickContact), tuple(loads),
    )
    compiled = compile_instrument(graph)
    return compiled.strings, compiled.pick, graph


def check_wires(strings, pick, compiled, contact):
    require(pick == contact, "graph pick mismatch")
    for wire, actual in zip(strings, compiled, strict=True):
        for key, value in vars(wire).items():
            require(np.array_equal(value, getattr(actual, key)),
                    f"graph string mismatch at {key}")
