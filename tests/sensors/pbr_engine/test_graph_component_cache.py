"""Component reuse preserves assembly numerics and source isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ContactProfile,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    clear_cache,
    compile_assembly,
    flat_plate_scene,
    sealed_box_lid,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import component_cache
from sensetwin.sensors.audio.pbr_engine.physics.graph.cache import (
    compile_assembly_with_components,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)


def _spec(load_n=1.0, pose_x=None):
    ports = (PortSpec("a", "area"), PortSpec("b", "area"))
    pose = {} if pose_x is None else {
        "group_face_position": (pose_x, 0.0, 0.0),
        "group_face_rotation": (
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    }
    element = ElementSpec(
        "block", "solid", "hardwood", (0.1, 0.08, 0.04),
        boundary="free", ports=ports, max_modes=4, **pose,
    )
    contact = JunctionSpec(
        "contact", "contact", ("block.a", "block.b"),
        contact_profile=ContactProfile(load_n, 0.01),
    )
    return AssemblySpec((element,), (contact,))


def _coupled_spec(load_n=1.0, pose_x=None):
    pose = {} if pose_x is None else {
        "group_face_position": (pose_x, 0.0, 0.0),
        "group_face_rotation": (
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    }
    elements = tuple(
        ElementSpec(
            name, "solid", "hardwood", (0.1, 0.08, 0.04),
            boundary="free", ports=(PortSpec("face", "area"),),
            max_modes=2, **pose,
        ) for name in ("a", "b")
    )
    contact = JunctionSpec(
        "contact", "contact", ("a.face", "b.face"),
        contact_profile=ContactProfile(load_n, 0.01),
    )
    return AssemblySpec(elements, (contact,))


def _assert_bank_equal(first, second):
    for name in ("frequency_hz", "rt60_s", "mass_kg", "radiation_gain",
                 "per_event_pickup_gains", "loss_eta",
                 "radiation_resistance", "plate_wavenumbers"):
        left, right = getattr(first.bank, name), getattr(second.bank, name)
        if left is None or right is None:
            assert left is right
        else:
            np.testing.assert_allclose(left, right, rtol=1.0e-13,
                                       atol=1.0e-15)
    for name in ("port_vectors", "port_vector_frames"):
        left, right = getattr(first, name), getattr(second, name)
        assert left.keys() == right.keys()
        for key in left:
            np.testing.assert_allclose(left[key], right[key], rtol=1.0e-13,
                                       atol=1.0e-15)
    assert first.diagnostics == second.diagnostics


def test_109_active_uniform_specs_need_only_five_component_builds(
        monkeypatch):
    calls = []
    original = component_cache.build_component

    def counted(element, named):
        calls.append((element, named))
        return original(element, named)

    monkeypatch.setattr(component_cache, "build_component", counted)
    cache = ComponentBuildCache()
    for index in range(109):
        spec = _spec(load_n=1.0 + index / 10.0, pose_x=(index % 5) * 0.01)
        compile_assembly_with_components(spec, cache)
    assert len(calls) == cache.misses == 5
    assert cache.hits == 104
    assert cache.stats == {"hits": 104, "misses": 5, "entries": 5}


def test_element_and_named_activation_never_alias():
    cache = ComponentBuildCache()
    element = _spec().elements[0]
    first = cache.component(element, frozenset({"a"}))
    second = cache.component(element, frozenset({"a", "b"}))
    other = cache.component(replace(element, max_modes=2),
                            frozenset({"a"}))
    assert first is not second and first is not other
    assert cache.stats == {"hits": 0, "misses": 3, "entries": 3}


def test_cached_arrays_and_apertures_are_isolated(monkeypatch):
    scene = flat_plate_scene(max_modes=2)
    element = replace(
        scene.elements[0],
        group_face_position=(0.1, 0.0, 0.0),
        group_face_rotation=(
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    original = component_cache.build_component(element, frozenset({"p0"}))
    monkeypatch.setattr(component_cache, "build_component",
                        lambda *_args: original)
    cache = ComponentBuildCache()
    first = cache.component(element, frozenset({"p0"}))
    original.M[:] = 99.0
    original.aperture.translation.setflags(write=True)
    original.aperture.translation[:] = 99.0
    original.aperture.base.receiver = np.full(3, 99.0)
    second = cache.component(element, frozenset({"p0"}))
    expected = second.M.copy()
    expected_translation = second.aperture.translation.copy()
    first.M[:] = -1.0
    first.port_maps["p0"][:] = -1.0
    first.aperture.translation[:] = -1.0
    first.aperture.base.receiver[:] = -1.0
    third = cache.component(element, frozenset({"p0"}))
    np.testing.assert_array_equal(third.M, expected)
    np.testing.assert_array_equal(third.aperture.translation,
                                  expected_translation)
    np.testing.assert_array_equal(second.M, expected)
    np.testing.assert_array_equal(third.aperture.base.receiver,
                                  second.aperture.base.receiver)
    assert cache.stats == {"hits": 2, "misses": 1, "entries": 1}


def test_concurrent_requests_build_one_component():
    cache = ComponentBuildCache()
    element = _spec().elements[0]
    barrier = Barrier(16)

    def request(_index):
        barrier.wait()
        return cache.component(element, frozenset())

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(request, range(16)))
    assert cache.stats == {"hits": 15, "misses": 1, "entries": 1}
    for result in results[1:]:
        np.testing.assert_array_equal(result.M, results[0].M)
        assert result is not results[0]


def test_component_aware_compile_matches_cold_fp64_compile():
    clear_cache()
    spec = sealed_box_lid()
    cold = compile_assembly(spec)
    cache = ComponentBuildCache()
    aware = compile_assembly_with_components(spec, cache)
    repeated = compile_assembly_with_components(spec, cache)
    assert aware is not repeated and aware.bank is not repeated.bank
    _assert_bank_equal(cold, aware)
    _assert_bank_equal(cold, repeated)
    assert cache.stats == {"hits": 2, "misses": 2, "entries": 2}


def test_opt_in_assembly_cache_reuses_only_equal_specs():
    clear_cache()
    spec = sealed_box_lid()
    cold = compile_assembly(spec)
    cache = ComponentBuildCache(cache_assemblies=True)
    first = compile_assembly_with_components(spec, cache)
    repeated = compile_assembly_with_components(spec, cache)
    changed = compile_assembly_with_components(
        replace(spec, name="different-display-name"), cache)
    assert first is not repeated
    assert first.bank is not repeated.bank
    assert first.bank.frequency_hz is repeated.bank.frequency_hz
    assert changed is not first
    _assert_bank_equal(cold, first)
    _assert_bank_equal(first, changed)
    cache.clear()
    assert compile_assembly_with_components(spec, cache) is not first


def test_contact_loads_and_group_pose_recompile_not_components():
    cache = ComponentBuildCache()
    first = compile_assembly_with_components(_coupled_spec(1.0), cache)
    loaded = compile_assembly_with_components(_coupled_spec(2.0), cache)
    assert first is not loaded
    assert cache.misses == 2
    assert not np.allclose(first.bank.frequency_hz, loaded.bank.frequency_hz)
    posed = compile_assembly_with_components(
        _coupled_spec(2.0, pose_x=0.1), cache)
    assert cache.misses == 4
    assert not np.allclose(first.bank.radiation_gain,
                           posed.bank.radiation_gain)


def test_pure_metadata_does_not_change_compiled_numerics():
    cache = ComponentBuildCache()
    base = _spec()
    element = base.elements[0]
    ports = tuple(replace(port, group_position=(1.0, 2.0, 3.0),
                          group_normal=(0.0, 1.0, 0.0),
                          group_direction=(0.0, 0.0, 1.0))
                  for port in element.ports)
    changed = AssemblySpec(
        (replace(element, ports=ports),), base.junctions,
        support_ports=("block.a", "block.b"), name="display-only",
    )
    first = compile_assembly_with_components(base, cache)
    second = compile_assembly_with_components(changed, cache)
    _assert_bank_equal(first, second)
    assert cache.misses == 2


def test_build_failure_is_not_cached(monkeypatch):
    cache = ComponentBuildCache()
    element = _spec().elements[0]

    def fail(*_args):
        raise ValueError("failed component")

    monkeypatch.setattr(component_cache, "build_component", fail)
    with pytest.raises(ValueError, match="failed component"):
        cache.component(element, frozenset())
    assert cache.stats == {"hits": 0, "misses": 1, "entries": 0}
