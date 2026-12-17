"""Bounded automatic-channel parallelism, isolation and native parity."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event, get_ident

import numpy as np
import pytest

from test_friction_render import (
    _cross_plan, _observation, _renderer, _source,
)
from test_native_batch import _pulse_inputs
from test_native_parity import native_lib
from test_prepared_automatic_pairwise import (
    _measured_observation, _with_microphones,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)
from sensetwin.sensors.audio.pbr_engine.render import spatial
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind, make_job,
)


def _automatic_observation():
    source = replace(
        _source(), member_a="bench", port_a="bench.plate.p0",
        member_b="A", port_b="A.block.p0", start_s=0.02, end_s=0.03,
        sample_times_s=np.array([0.02, 0.03]))
    return replace(
        _with_microphones(_measured_observation()), friction_sources=(source,))


class _FakePlan:
    object_energy = True

    def __init__(self, cache, on_reference=None, on_render=None,
                 on_close=None, created=None):
        self.cache = cache
        self.meta = {"reference_cache": id(cache)}
        self.on_reference = on_reference
        self.on_render = on_render
        self.on_close = on_close
        self.created = created
        self.closed = False

    @property
    def prepared(self):
        return self

    def clone_for_channel(self):
        clone = _FakePlan(
            ComponentRadiationCache(), self.on_reference, self.on_render,
            self.on_close, self.created)
        if self.created is not None:
            self.created.append(clone)
        return clone

    def reference_metadata(self):
        if self.on_reference is not None:
            self.on_reference(self)
        return {"reference_cache": id(self.cache)}

    def render(self, _renderer=None, _obs=None):
        if self.on_render is not None:
            self.on_render(self)
        context = spatial._active_listener.get()
        value = float(context.spec.id[-1]) + 1.0
        return (np.full(context.positions.shape[0], value,
                        dtype=np.float32),
                {"channel": context.spec.id, "cache": id(self.cache)})

    def close(self):
        self.closed = True
        if self.on_close is not None:
            self.on_close(self)


def _forbidden_finalize(*_args):
    raise AssertionError("object-energy channels must skip listener credit")


def _track_plan_closes(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.prepared import (
        SourceRenderPlan,
    )
    closed = []
    close = SourceRenderPlan.close

    def tracked_close(plan):
        closed.append(plan)
        close(plan)

    monkeypatch.setattr(SourceRenderPlan, "close", tracked_close)
    return closed


def test_parallel_channels_keep_order_and_private_plan_caches(monkeypatch):
    obs = _automatic_observation()
    closed = _track_plan_closes(monkeypatch)
    barrier = Barrier(2)
    release = Event()
    plans, all_plans, events, completed, workers = [], [], [], [], []

    def prepare(_renderer, _obs):
        plan = _FakePlan(
            ComponentRadiationCache(),
            lambda item: events.append(("reference", item)),
            render, created=all_plans)
        plans.append(plan)
        all_plans.append(plan)
        return plan

    def render(plan):
        events.append(("render", plan))
        context = spatial._active_listener.get()
        assert spatial._registered_sources.get() == ()
        workers.append(get_ident())
        barrier.wait(timeout=5.0)
        if context.spec.id == "mic_1":
            completed.append(context.spec.id)
            release.set()
        else:
            assert release.wait(timeout=5.0)
            completed.append(context.spec.id)

    monkeypatch.setattr(spatial, "_prepare_source_plan", prepare)
    monkeypatch.setattr(spatial, "_cuda_available", lambda: True)
    renderer = type("Renderer", (), {
        "_finalize_listener_pcm": staticmethod(_forbidden_finalize)})()
    audio, metadata = spatial.render_spatial_48k(renderer, obs)

    assert completed == ["mic_1", "mic_0"]
    assert len(set(workers)) == 2
    assert metadata["microphone_ids"] == ["mic_0", "mic_1"]
    assert metadata["moving"] is False
    assert [row["channel"] for row in metadata["channels"]] == [
        "mic_0", "mic_1"]
    assert metadata["reference_cache"] == id(plans[0].cache)
    assert len(plans) == 1 and len(all_plans) == 3
    assert len(closed) == 2
    assert plans[0].closed
    assert all(plan.prepared is None for plan in closed)
    assert len({id(plan.cache) for plan in all_plans}) == 3
    assert events[0] == ("reference", plans[0])
    assert sum(kind == "render" for kind, _plan in events) == 2
    np.testing.assert_array_equal(audio[:, 0], [1.0, 2.0])


def test_parallel_failure_drains_and_closes_without_partial_channels(
        monkeypatch):
    failed = Event()
    plans, created = [], []
    closed = _track_plan_closes(monkeypatch)

    def prepare(_renderer, _obs):
        plan = _FakePlan(object())
        plans.append(plan)
        created.append(plan)
        return plan

    def clone(plan):
        item = _FakePlan(
            ComponentRadiationCache(), on_render=plan.on_render,
            created=created)
        created.append(item)
        return item

    def render(_plan):
        context = spatial._active_listener.get()
        if context.spec.id == "mic_1":
            failed.set()
            raise RuntimeError("channel failed")
        assert failed.wait(timeout=5.0)

    def prepare_with_failure(renderer, obs):
        plan = prepare(renderer, obs)
        plan.on_render = render
        plan.clone_for_channel = lambda: clone(plan)
        return plan

    monkeypatch.setattr(spatial, "_prepare_source_plan", prepare_with_failure)
    monkeypatch.setattr(spatial, "_cuda_available", lambda: True)
    with pytest.raises(RuntimeError, match="channel failed"):
        spatial.render_spatial_48k(
            type("Renderer", (), {})(), _automatic_observation())
    assert len(created) == 3
    assert len(closed) == 2
    assert plans[0].closed
    assert all(plan.prepared is None for plan in closed)
    assert failed.is_set()


def test_missing_cuda_hard_fails_without_channel_fallback(monkeypatch):
    plans, workers, all_plans = [], [], []
    closed = _track_plan_closes(monkeypatch)

    def prepare(_renderer, _obs):
        plan = _FakePlan(object(), on_render=lambda _item:
                         workers.append(get_ident()), created=all_plans)
        plans.append(plan)
        all_plans.append(plan)
        return plan

    monkeypatch.setattr(spatial, "_prepare_source_plan", prepare)
    monkeypatch.setattr(spatial, "_cuda_available", lambda: False)
    renderer = type("Renderer", (), {
        "_finalize_listener_pcm": staticmethod(_forbidden_finalize)})()
    with pytest.raises(RuntimeError, match="backend=cuda device=cuda"):
        spatial.render_spatial_48k(renderer, _automatic_observation())
    assert len(plans) == 1 and len(all_plans) == 1
    assert not closed
    assert plans[0].closed
    assert not workers
    assert plans[0].closed


def test_explicit_serial_dispatch_does_not_require_cuda(monkeypatch):
    plans, workers, all_plans = [], [], []
    _track_plan_closes(monkeypatch)

    def prepare(_renderer, _obs):
        plan = _FakePlan(object(), on_render=lambda _item:
                         workers.append(get_ident()), created=all_plans)
        plans.append(plan)
        all_plans.append(plan)
        return plan

    monkeypatch.setattr(spatial, "_prepare_source_plan", prepare)
    monkeypatch.setattr(
        spatial, "_cuda_available",
        lambda: pytest.fail("explicit serial dispatch probed CUDA"))
    renderer = type("Renderer", (), {
        "channel_dispatch": "serial",
        "_finalize_listener_pcm": staticmethod(_forbidden_finalize)})()
    audio, metadata = spatial.render_spatial_48k(
        renderer, _automatic_observation())
    assert workers == [get_ident(), get_ident()]
    assert audio.shape[0] == 2
    assert len({row["cache"] for row in metadata["channels"]}) == 2


def test_real_automatic_plan_serial_and_parallel_audio_match(
        native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    renderer.channel_dispatch = "serial"
    obs = replace(_observation((_source(),)), group_auto_measured=True)
    obs = _with_microphones(obs)
    monkeypatch.setattr(
        friction_prepared, "_plans",
        lambda _obs: ((0.0, obs.duration_s, _cross_plan()),))
    prepare = spatial._prepare_source_plan
    calls = []

    def counted_prepare(renderer, obs):
        calls.append(obs)
        return prepare(renderer, obs)

    monkeypatch.setattr(spatial, "_prepare_source_plan", counted_prepare)
    monkeypatch.setattr(spatial, "_cuda_available", lambda: False)
    serial, _ = spatial.render_spatial_48k(renderer, obs)
    assert len(calls) == 1
    renderer.channel_dispatch = "auto"
    renderer.modal_state = {}
    monkeypatch.setattr(spatial, "_cuda_available", lambda: True)
    parallel, metadata = spatial.render_spatial_48k(renderer, obs)
    assert len(calls) == 2
    assert metadata["microphone_ids"] == ["mic_0", "mic_1"]
    np.testing.assert_allclose(parallel, serial, rtol=1.0e-12, atol=1.0e-14)
    assert np.any(parallel != 0.0)
    assert not np.array_equal(parallel[0], parallel[1])


def test_native_batch_concurrent_calls_match_serial_ab(native_lib):
    batch = NativeBatch(native_lib)

    def run(index):
        events = _pulse_inputs()[0].copy()
        events[0, 3] *= index + 1.0
        pulses = np.full((1, 512), np.nan)
        derivatives = np.full((1, 512), np.nan)
        job = make_job(
            PbrJobKind.PREPARE_IMPACT_PULSES, events=events, n_events=1,
            out_pulses=pulses, out_derivatives=derivatives, pulse_stride=512,
            n_samples=2048)
        np.testing.assert_array_equal(batch.run([job]), [0])
        return pulses, derivatives

    expected = [run(1), run(2)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = list(executor.map(run, (1, 2)))
    for observed, reference in zip(actual, expected):
        np.testing.assert_array_equal(observed[0], reference[0])
        np.testing.assert_array_equal(observed[1], reference[1])
