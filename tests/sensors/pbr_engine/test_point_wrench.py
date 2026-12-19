"""Point projection reuses inertia while reading current mode shapes."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import point_wrench as wrench
from sensetwin.sensors.audio.pbr_engine.render.point_motion import Motion
from test_point_trial import scene


def test_reuse_with_new_modes(scene):
    group, = scene.plan.groups
    assembly = group.compiled
    element = assembly.spec.elements[0]
    source = assembly.radiation_source
    blocks = tuple(-block for block in source.blocks)
    flipped = replace(source, blocks=blocks)
    changed = replace(assembly, radiation_source=flipped)
    first = wrench._angular_rows(assembly, element, 0)
    hits = wrench._inertia.cache_info().hits
    second = wrench._angular_rows(changed, element, 0)
    assert wrench._inertia.cache_info().hits == hits + 1
    assert np.any(first)
    np.testing.assert_array_equal(second, -first)


def test_inertia_key(scene, monkeypatch):
    group, = scene.plan.groups
    element = group.compiled.spec.elements[0]
    other = replace(element, id="other")
    calls = []

    def record(spec, names):
        calls.append((spec, names))
        return original(spec, names)

    original = wrench.build_component
    monkeypatch.setattr(wrench, "build_component", record)
    wrench._inertia.cache_clear()
    empty = frozenset()
    named = frozenset([element.ports[0].id])
    expected = [(element, empty), (element, named), (other, named)]
    for key in expected * 2:
        wrench._inertia(*key)
    assert calls == expected


def _plate(scene):
    group, = scene.plan.groups
    bank = group.compiled
    index = next(i for i, e in enumerate(bank.spec.elements)
                 if e.id == "bench.plate")
    return bank, index, bank.spec.elements[index]


def _direct(element, position, rows):
    """Independently compile the same component with a moved port."""
    port = replace(element.ports[0], position=tuple(position))
    spec = replace(element, ports=(port, *element.ports[1:]))
    component = wrench.build_component(spec, frozenset())
    mapping = component.vector_port_maps[port.id]
    return rows.T @ mapping.columns @ mapping.frame.T


def test_point_motion_uses_current_position(scene):
    bank, index, element = _plate(scene)
    rows = bank.radiation_source.blocks[index]
    members = {(0, "bench"): ("group", bank)}
    ports = {}
    ref = "bench.plate.p"
    base = wrench._port(bank, ref)
    for x in (.038, -.044, 0.):
        point = np.array([x, x / 2, .01])
        _, side = wrench._side(0, ref, members, ports, None, point)
        actual = wrench.point_pickup(point, *side)
        expected = _direct(element, point, rows)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(actual, base[1])
    assert len(ports) == 1


def test_rotated_pickup_work_and_subdivision(scene):
    bank, index, element = _plate(scene)
    q = np.sqrt(.5)
    pose = (.1, -.2, .3, 0., q, 0., q)
    motion = Motion({element.id: (pose, pose)}, {})
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    local = np.array([.062, .038, .01])
    point = pose[:3] + rotation @ local
    base, sample = wrench._resolve(bank, "bench.plate.p", motion)
    side = wrench._located(base, sample, point)
    pickup = wrench.point_pickup(point, *side)
    rows = bank.radiation_source.blocks[index]
    direct = _direct(element, local, rows) @ rotation.T
    np.testing.assert_allclose(pickup, direct, atol=1e-12)
    force = np.array([.7, .2, -.5])
    dq = np.linspace(-.1, .3, len(rows.T))
    split = pickup @ (.25 * force) + pickup @ (.75 * force)
    np.testing.assert_allclose(split @ dq, force @ (direct.T @ dq))
