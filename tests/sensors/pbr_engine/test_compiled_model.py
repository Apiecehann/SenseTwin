"""Compare native compilation against the independent dense diagnostic."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.compiled_model import (
    compile_model,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import numeric
from tests.sensors.pbr_engine import graph_bench, graph_driven
from test_native_string import stream
from test_native_strings import group
from test_string_bridge import BODY, PICK, START, WIRE


def _reference(monkeypatch):
    original = graph_bench.damping

    def midpoint(mesh, u, step):
        return original(mesh, u, 2*step)

    monkeypatch.setattr(graph_bench, "damping", midpoint)


@pytest.mark.parametrize("wires", [
    [WIRE],
    [replace(WIRE, spans=2), replace(WIRE, spans=6, relaxation_s=1e-5)],
])
def test_coefficients(stream, monkeypatch, wires):
    _reference(monkeypatch)
    b = group(stream, wires)._state.bridge
    rng = np.random.default_rng(123)
    b.q[:b.mesh.ndof] = rng.normal(size=b.mesh.ndof)*1e-8
    b.v[:] = rng.normal(size=b.mesh.ndof)
    b.loads[0].state._x[:] = 1+2j
    b.loads[1].state._v[:] = 0.3
    actual = compile_model(BODY, wires, b.pick, b.tip, b.loads, q=b.q, v=b.v)
    for step, compiled in enumerate((actual.whole, actual.half), 1):
        u, expected = graph_bench.pack(BODY, wires, b.q, b.v, step)
        np.testing.assert_allclose(compiled, expected, rtol=1e-11, atol=1e-10)
    expected = graph_driven.parameters(b, u)
    np.testing.assert_allclose(
        actual.params, expected, rtol=1e-12, atol=1e-14,
    )
    coords = np.concatenate((*graph_driven.coordinates(b), 0.), axis=None)
    np.testing.assert_allclose(actual.coordinates(), coords, atol=1e-14)


def test_zero_mode_and_travel(stream):
    b = stream._state.bridge
    body = replace(BODY, omega=[0.])
    q = b.q.copy()
    q[-1] = 1e-6
    model = compile_model(body, [WIRE], PICK, START, b.loads, q=q)
    n = model.dof
    for data in (model.whole, model.half):
        assert data[3] == data[2]/4
        assert data[3+n] == 0
        assert data[3+2*n] == 1
    np.testing.assert_array_equal(model.coordinates()[:len(q)], q)


def test_invalid_declarations(stream):
    loads = stream._state.bridge.loads
    with pytest.raises(ValueError):
        compile_model(BODY, [WIRE], PICK, np.zeros(3), loads)
    with pytest.raises(ValueError):
        compile_model(BODY, [WIRE], replace(PICK, node=9), START, loads)
    with pytest.raises(ValueError):
        numeric(200, [1, 1, 1, 1, 1, 0, 1, 2], [1], 200)
    with pytest.raises(ValueError):
        numeric(201, [1, 1], [1], 5)
