"""Current-core rendering has no tail wait and preserves modal state."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession
from test_render_session import ModalRenderer, _window
from fixtures import make_renderer, observation
from sensetwin.sensors.audio.pbr_engine.render.plan_cache import (
    clear_plan_cache,
)
from sensetwin.sensors.audio.pbr_engine.render.pcm import OrderedPCMWriter


def _session(renderer, tmp_path):
    return RenderSession(renderer, tmp_path / "core.wav", channels=1)


def test_render_core_has_exact_shape_and_no_tail_wait(tmp_path):
    renderer = ModalRenderer()
    session = _session(renderer, tmp_path)
    obs = _window(4800, 0, 1600, 0, 3200, impulse=200)
    audio = session.render_core(obs, 0)
    assert audio.shape == (1, 1600)
    assert renderer.calls == 1
    assert obs._stream_span == (0, 1600)
    assert session.position == 0
    assert session.window_count == 1
    assert session.modal_state[("g", ("m",))][0][0] != 0.0


def test_render_core_consecutive_state_matches_window(tmp_path):
    core_renderer = ModalRenderer()
    window_renderer = ModalRenderer()
    core = _session(core_renderer, tmp_path / "a")
    window = _session(window_renderer, tmp_path / "b")
    position = 0
    for start in range(0, 4800, 1600):
        obs = _window(4800, start, start + 1600, 0, 0, impulse=200)
        actual = core.render_core(obs, start)
        expected = window.render_window(obs, start, core_count=1600)
        np.testing.assert_array_equal(actual, expected)
        assert core.position == window.position == start
        position += actual.shape[1]
        core.position += actual.shape[1]
        window.position += expected.shape[1]
    assert position == 4800
    assert core.checksum() == window.checksum()


def test_render_core_is_deterministic_and_validates_count(tmp_path):
    def render():
        session = _session(ModalRenderer(), tmp_path)
        return session.render_core(_window(1600, 0, 1600, 0, 0), 0)

    np.testing.assert_array_equal(render(), render())
    session = _session(ModalRenderer(), tmp_path)
    obs = _window(1600, 0, 1600, 0, 0)
    with pytest.raises(ValueError, match="consecutive"):
        session.render_core(obs, 10)
    with pytest.raises(ValueError, match="core_count"):
        session.render_core(obs, 0, core_count=1601)
    with pytest.raises(ValueError, match="core_count"):
        session.render_core(obs, 0, core_count=0)


def test_render_core_does_not_retain_observation_history(tmp_path):
    renderer = ModalRenderer()
    session = _session(renderer, tmp_path)
    first = _window(1600, 0, 1600, 0, 0)
    session.render_core(first, 0)
    session.position = 1600
    second = replace(first, n_samples=1600, drive=np.zeros(1600))
    session.render_core(second, 1600)
    assert not hasattr(session, "observation")
    assert session.position == 1600


def test_physical_render_core_matches_window_and_fresh_plan(tmp_path):
    obs = replace(observation("wood"), duration_s=0.1, n_samples=4800)
    core = _session(make_renderer(), tmp_path / "core")
    window = _session(make_renderer(), tmp_path / "window")
    first_obs = obs
    for start in (0, 1600):
        obs = replace(obs, events=[] if start else first_obs.events)
        actual = core.render_core(obs, start)
        if start == 0:
            first_actual = actual
        expected = window.render_window(obs, start, core_count=1600)
        np.testing.assert_allclose(
            actual, expected, rtol=1.0e-6, atol=1.0e-6)
        core.position += 1600
        window.position += 1600
    clear_plan_cache()
    fresh = _session(make_renderer(), tmp_path / "fresh")
    expected = fresh.render_core(first_obs, 0)
    clear_plan_cache()
    warm = _session(make_renderer(), tmp_path / "warm")
    warm.render_core(first_obs, 0)
    warm.position = 1600
    actual = warm.render_core(first_obs, 1600)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(
        first_actual, expected, rtol=1.0e-6, atol=1.0e-6)


def test_delivery_clip_is_final_only_and_reports_overload(tmp_path):
    path = tmp_path / "overload.wav"
    audio = np.array([[2., .5], [-3., .25]])
    with OrderedPCMWriter(path, 2) as writer:
        writer.write_window(audio, 0)
        stats = writer.delivery_statistics()
        writer.commit()
    assert stats["physical_pre_clip_peak"] == 3.
    assert stats["delivery_peak"] <= 1.
    assert stats["clipped_sample_fraction"] == .5
    assert stats["clipped_energy_fraction"] == pytest.approx(
        13. / 13.3125)


def test_bilateral_modal_evidence_failure_is_explicit():
    from sensetwin.learning.visualization.render_driver import (
        _require_bilateral_evidence,
    )
    from types import SimpleNamespace

    row = SimpleNamespace(power_w=1.0)
    window = SimpleNamespace(friction_chunks=(SimpleNamespace(rows=(row,)),),
                             observation=SimpleNamespace(friction_sources=()))
    with pytest.raises(ValueError, match="lacks measured sources"):
        _require_bilateral_evidence(SimpleNamespace(renderer=object()), window)


def test_zero_power_friction_chunks_remain_silent_measured_evidence():
    from types import SimpleNamespace
    from sensetwin.learning.visualization.render_driver import (
        _require_bilateral_evidence,
    )

    row = SimpleNamespace(power_w=0.0, tangential_force_world_n=(1., 0., 0.))
    window = SimpleNamespace(friction_chunks=(SimpleNamespace(rows=(row,)),),
        observation=SimpleNamespace(friction_sources=()))
    _require_bilateral_evidence(SimpleNamespace(renderer=object()), window)


@pytest.mark.parametrize("power", [0.0, 1.0e-15])
def test_subthreshold_friction_power_matches_source_filter(power):
    from types import SimpleNamespace
    from sensetwin.learning.visualization.render_driver import (
        _require_bilateral_evidence,
    )

    row = SimpleNamespace(power_w=power)
    window = SimpleNamespace(friction_chunks=(SimpleNamespace(rows=(row,)),),
        observation=SimpleNamespace(friction_sources=()))
    _require_bilateral_evidence(SimpleNamespace(renderer=object()), window)


def test_render_session_propagates_collision_cluster_evidence(tmp_path):
    cluster = {"count": 1, "allowance_j": 1., "modal_work_j": .2,
               "direct_self_energy_j": .1, "total_work_j": .3,
               "max_utilization": .3, "cap_ok": True}

    class ClusterRenderer(ModalRenderer):
        def render_stream_window(self, observation):
            audio, meta = super().render_stream_window(observation)
            return audio, {**meta, "impact_clusters": cluster}

    session = _session(ClusterRenderer(), tmp_path)
    session.render_window(_window(1600, 0, 1600, 0, 0), 0)
    assert session.metrics.as_dict()["impact_clusters"] == cluster


def test_flushed_tail_contributes_to_delivery_overload_statistics():
    from types import SimpleNamespace
    from sensetwin.learning.visualization.render_driver import _flush_tail
    from sensetwin.sensors.audio.pbr_engine.render.metrics import MetricsReducer

    tail = np.zeros((2, 1600))
    tail[0, 0] = 2.5
    metrics = MetricsReducer()
    metrics.add(np.zeros((2, 1600)), 0)
    session = SimpleNamespace(position=1600, state_checksum="state",
        metrics=metrics, flush_tail=lambda _observation: tail)
    writer = SimpleNamespace(write_window=lambda *_args: None)
    _flush_tail(session, writer, SimpleNamespace(observation=object()), 3200)
    report = metrics.as_dict()
    assert report["physical_pre_clip_peak"] == 2.5
    assert report["clipped_sample_count"] == 1
    assert report["clipped_sample_fraction"] == pytest.approx(1. / 6400.)
