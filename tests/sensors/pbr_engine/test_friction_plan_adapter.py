"""Standalone friction plans retain source-oriented hold geometry."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.render import friction_plan
from sensetwin.sensors.audio.pbr_engine.render import friction_source_plan
from test_friction_render import SPEC, _observation, _source
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObject
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)


def _hold(*, reversed_ports=False, normal=(0.0, 0.0, -1.0)):
    ports = ("B.plate.p0", "A.plate.p0") if reversed_ports else (
        "A.plate.p0", "B.plate.p0")
    return ContactRecord.sustained(
        0.0, 0.1, 10.0, port_a=ports[0], port_b=ports[1], normal=normal)


def _source_hold(source, hold):
    obs = replace(_observation((source,)), group_holds=(hold,))
    return friction_plan._source_hold(obs, source)


@pytest.mark.parametrize("reversed_ports", [False, True])
def test_matched_hold_normal_is_source_oriented(reversed_ports):
    source = _source()
    authored = _hold(reversed_ports=reversed_ports)
    hold = _source_hold(source, authored)
    assert (hold.port_a, hold.port_b) == (source.port_a, source.port_b)
    expected = (-np.asarray(authored.normal) if reversed_ports
                else authored.normal)
    np.testing.assert_allclose(hold.normal, expected)


@pytest.mark.parametrize("reversed_ports", [False, True])
def test_missing_hold_normal_uses_source_normal_without_reversing(
        reversed_ports):
    source = _source()
    hold = _source_hold(source, _hold(
        reversed_ports=reversed_ports, normal=None))
    assert (hold.port_a, hold.port_b) == (source.port_a, source.port_b)
    np.testing.assert_allclose(hold.normal, source.normal[0])


def test_body_local_geometry_uses_shared_contact_position(monkeypatch):
    source = replace(
        _source(local=True),
        position_body_m=np.tile([1.0, 2.0, 3.0], (2, 1)))
    objects = (GroupObject("A", SPEC, 1.0), GroupObject("B", SPEC, 1.0))
    obs = replace(_observation((source,)), group_objects=objects,
                  group_auto_measured=True)
    captured = {}

    def compile_plan(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(friction_plan, "compile_group_plan", compile_plan)
    cache = ComponentBuildCache()
    friction_plan.standalone_friction_plan(
        obs, source, objects, component_cache=cache)
    assert captured["component_cache"] is cache
    preload = captured["preloads"][0]
    np.testing.assert_allclose(preload.position_m, (1.0, 2.0, 3.0))
    np.testing.assert_allclose(preload.normal, source.normal[0])


def test_source_plan_forwards_component_cache_to_standalone(monkeypatch):
    source = _source()
    obs = _observation((source,))
    cache = ComponentBuildCache()
    captured = {}

    def standalone(_obs, _source, component_cache=None):
        captured["component_cache"] = component_cache
        return object()

    monkeypatch.setattr(friction_source_plan, "standalone_plan", standalone)
    friction_source_plan.source_plan(
        obs, source, (), component_cache=cache)
    assert captured["component_cache"] is cache


def test_standalone_plan_forwards_component_cache_to_group(monkeypatch):
    source = _source()
    obs = _observation((source,))
    cache = ComponentBuildCache()
    captured = {}

    def compile_plan(*_args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(friction_source_plan, "compile_group_plan",
                        compile_plan)
    friction_source_plan.standalone_plan(
        obs, source, component_cache=cache)
    assert captured["component_cache"] is cache
