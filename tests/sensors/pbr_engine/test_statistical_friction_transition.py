"""Linear contact superposition replaces membership mixing and rebalancing."""
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import GroupObject
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from tests.sensors.pbr_engine.test_statistical_friction import (
    OBJECTS, _chunk, _row, _window,
)


def _support_objects():
    port = PortSpec("p", "point", radius_m=0.01)
    element = ElementSpec("e", "solid", "wood", (0.03, 0.01, 0.01),
                          boundary="free", rigid_body=True, ports=(port,))
    support = GroupObject("support", AssemblySpec((element,), ()), 0.5)
    return OBJECTS + (support,)


def _two_sources():
    first = _row(source="a", segment="a", start=0.0, end=0.5)
    second = copy(_row(source="b", segment="b", start=0.1, end=0.5))
    second.port_a = "support.e.p"
    return _chunk((first,)), replace(_chunk((second,)), member_a="support")


def test_multi_source_window_is_exact_additive_superposition():
    chunks = _two_sources()
    together = StatisticalFrictionRenderer(_support_objects())
    pcm = np.zeros((24000, 1))
    together.render_window(_window(), chunks, pcm)
    separate = StatisticalFrictionRenderer(_support_objects())
    expected = np.zeros((24000, 1))
    for chunk in chunks:
        separate.render_chunk(chunk, expected)
    np.testing.assert_allclose(pcm, expected, rtol=0.0, atol=1.e-12)


def test_multi_source_window_preserves_prefilled_pcm():
    chunks = _two_sources()
    renderer = StatisticalFrictionRenderer(_support_objects())
    pcm = np.full((24000, 1), 2.0)
    before = pcm.copy()
    renderer.render_window(_window(), chunks, pcm)
    reference = StatisticalFrictionRenderer(_support_objects())
    expected = np.zeros((24000, 1))
    reference.render_window(_window(), chunks, expected)
    np.testing.assert_allclose(pcm, before + expected, rtol=0.0,
                               atol=1.e-12)


def test_entering_source_does_not_rescale_incumbent():
    first = _row(source="a", segment="a", start=0.0, end=1.0)
    second = copy(_row(source="b", segment="b", start=0.25, end=1.0))
    second.port_a = "support.e.p"
    chunks = (_chunk((first,), stop=48000),
              replace(_chunk((second,), stop=48000), member_a="support"))
    together = StatisticalFrictionRenderer(_support_objects())
    pcm = np.zeros((48000, 1))
    together.render_window(_window(stop=48000), chunks, pcm)
    incumbent = StatisticalFrictionRenderer(_support_objects())
    expected = np.zeros((48000, 1))
    incumbent.render_chunk(chunks[0], expected)
    entering = StatisticalFrictionRenderer(_support_objects())
    other = np.zeros((48000, 1))
    entering.render_chunk(chunks[1], other)
    np.testing.assert_allclose(pcm[9600:4800 + 4800],
                               expected[9600:4800 + 4800], rtol=0.0,
                               atol=1.e-12)
    np.testing.assert_allclose(pcm, expected + other, rtol=0.0, atol=1.e-12)


def test_window_result_is_independent_of_source_order():
    chunks = _two_sources()
    first = StatisticalFrictionRenderer(_support_objects())
    second = StatisticalFrictionRenderer(_support_objects())
    pcm = np.zeros((24000, 1))
    other = np.zeros((24000, 1))
    first.render_window(_window(), chunks, pcm)
    second.render_window(_window(), chunks[::-1], other)
    np.testing.assert_allclose(pcm, other, rtol=0.0, atol=1.e-12)


def test_dynamic_contact_runs_are_not_cached_as_one_frozen_plan():
    rows = (_row(end=0.25, load=1.0, force=0.01, speed=0.1),
            _row(start=0.25, end=0.5, load=8.0, force=1.6, speed=0.2))
    renderer = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk(rows), pcm)
    row = renderer.meta["energy"]["pair_energy"][0]
    assert row["reference_load_n"] == pytest.approx(8.0)
    assert row["contact_mu"] == pytest.approx(0.2)
    assert renderer.meta["cache"]["compiles"] >= 2


def test_stable_ledgers_separate_source_segment_and_contact():
    first = _row(source="a", segment="one")
    second = _row(source="a", segment="two", start=0.25, end=0.5)
    renderer = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk((first, second)), pcm)
    rows = renderer.meta["energy"]["pair_energy"]
    assert len(rows) == 2
    assert {row["segment_id"] for row in rows} == {"one", "two"}


def test_no_contact_state_mixer_or_membership_weights_remain():
    from sensetwin.sensors.audio.pbr_engine.render import (
        statistical_friction_transition as transition,
    )
    assert not hasattr(transition, "ContactStateMixer")
    renderer = StatisticalFrictionRenderer(OBJECTS)
    assert not hasattr(renderer, "mixer")
