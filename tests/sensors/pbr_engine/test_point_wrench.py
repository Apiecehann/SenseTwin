"""Point projection reuses inertia while reading current mode shapes."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import point_wrench as wrench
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
