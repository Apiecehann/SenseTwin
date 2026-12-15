"""Discrete impacts remain present beside bilateral friction sources."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.friction_impacts import (
    _compiled_event_pressure,
    prepare_friction_impacts,
    render_friction_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    PreparedFrictionRender,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)


def test_prepare_returns_no_impacts_for_empty_events():
    assert prepare_friction_impacts(object(), SimpleNamespace(events=())) == ()


def test_prepare_uses_raw_group_intervals():
    interval = object()
    prepared = SimpleNamespace(intervals=(interval,))
    import sensetwin.sensors.audio.pbr_engine.render.group_prepared as group

    original = group.prepare_group_source
    try:
        group.prepare_group_source = lambda *_args, **_kwargs: prepared
        result = prepare_friction_impacts(
            object(), SimpleNamespace(events=(object(),)))
    finally:
        group.prepare_group_source = original
    assert result == (interval,)


def test_raw_render_sums_impacts_before_finalization():
    class Impact:
        def render_raw_into(self, _renderer, audio):
            audio += (0.25, -0.5)

    accumulator = np.zeros(2)
    audio = render_friction_impacts(
        object(), (Impact(), Impact()), 2, accumulator)
    assert audio is accumulator
    np.testing.assert_allclose(audio, [0.5, -1.0])


def test_raw_render_allocates_missing_accumulator():
    audio = render_friction_impacts(object(), (), 3)
    assert audio.shape == (3,)
    assert audio.dtype == np.float64
    np.testing.assert_array_equal(audio, np.zeros(3))


def test_friction_render_raw_adds_discrete_impact_pressure():
    class Impact:
        def render_raw_into(self, _renderer, audio):
            audio += 1.0

    prepared = PreparedFrictionRender((), 2, {"friction_direct": False},
                                      (Impact(),))
    audio, meta = prepared.render_raw(object(), False)
    np.testing.assert_allclose(audio, [1.0, 1.0])
    assert meta["friction_direct"] is False


def test_compiled_event_pressure_sums_sources_in_order():
    first = np.array([0.0, 1.0])
    second = np.array([0.0, -0.5, 0.25])
    pressure = _compiled_event_pressure({0: (first, second)}, 0)
    np.testing.assert_array_equal(pressure, [0.0, 0.5, 0.25])


def test_missing_compiled_event_pressure_fails_closed():
    with pytest.raises(ModalEnergyError, match="no compiled direct"):
        _compiled_event_pressure({}, 0)
