"""Streaming friction state parity, bank identity and commit atomicity."""
from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from dataclasses import replace
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import _bank, native_lib
from sensetwin.sensors.audio.pbr_engine.render import channel_dispatch
from sensetwin.sensors.audio.pbr_engine.render import friction, friction_batch
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession


class _NativeRenderer:
    def __init__(self, library, parallel):
        self.native_batch = NativeBatch(library)
        self.modal_state = {}
        self.parallel = parallel

    def render_stream_window(self, obs):
        contexts = tuple(SimpleNamespace(
            spec=SimpleNamespace(id=f"mic-{index}")) for index in range(2))
        track = SimpleNamespace(contexts=contexts, moving=False)
        plan = SimpleNamespace(object_energy=True)
        return channel_dispatch.render_channels(
            self, obs, track, {}, plan, self.parallel, active_listener,
            ContextVar("channel_test_sources", default=()))


class _NativePlan:
    def __init__(self, renderer, obs):
        self.renderer = renderer
        self.obs = obs

    def reference_metadata(self):
        return {}

    def render(self):
        item = SimpleNamespace(
            group="g", members=("m",), bank=replace(_bank()),
            drive=self.obs.drive, start=0)
        prepared = SimpleNamespace(
            sources=(SimpleNamespace(banks=(item,)),),
            n_samples=self.obs.n_samples)
        audio = np.zeros(self.obs.n_samples)
        friction_batch.render_prepared(self.renderer, prepared, audio)
        return audio, {}

    def close(self):
        pass


def _channel_plan(renderer, obs, _source_plan):
    return _NativePlan(renderer, obs)


def _local_gains(*_args):
    listener = active_listener.get()
    gain = 1.0 if listener is None else (
        1.0 if listener.spec.id == "mic-0" else 2.0)
    return np.array([gain]), np.zeros(1), 0


@pytest.fixture(autouse=True)
def _native_friction_window(monkeypatch):
    monkeypatch.setattr(channel_dispatch, "_channel_plan", _channel_plan)
    monkeypatch.setattr(
        friction, "_bank_window",
        lambda _bank, drive, *_args: (0, drive.shape[1], 0))
    monkeypatch.setattr(friction_batch, "local_gains", _local_gains)


def _observation(drive):
    return SimpleNamespace(n_samples=drive.shape[1], drive=drive)


def test_serial_parallel_two_window_pcm_state_and_checksum_match(
        native_lib, tmp_path):
    drive = np.sin(np.arange(480) * 0.17).reshape(1, -1)
    reference, _ = _NativeRenderer(
        native_lib, False).render_stream_window(_observation(drive))
    sessions = []
    for parallel in (False, True):
        renderer = _NativeRenderer(native_lib, parallel)
        session = RenderSession(renderer, tmp_path / f"{parallel}.wav")
        first = session.render_window(_observation(drive[:, :240]), 0)
        first_keys = set(session.modal_state)
        first_checksum = session.checksum()
        session.position = 240
        second = session.render_window(_observation(drive[:, 240:]), 240)
        assert set(session.modal_state) == first_keys
        assert session.checksum() != first_checksum
        sessions.append((session, np.concatenate((first, second), axis=1)))
    serial, serial_pcm = sessions[0]
    parallel, parallel_pcm = sessions[1]
    np.testing.assert_array_equal(parallel_pcm, serial_pcm)
    np.testing.assert_allclose(serial_pcm, reference, rtol=0.0, atol=0.0)
    assert serial.modal_state.keys() == parallel.modal_state.keys()
    for key in serial.modal_state:
        np.testing.assert_array_equal(
            parallel.modal_state[key], serial.modal_state[key])
    assert serial.state_checksum == parallel.state_checksum
    assert serial.state_checksum != hashlib.sha256(b"").hexdigest()
    assert np.any(serial_pcm != 0.0)


def _prepared_bank(bank, count=16):
    item = SimpleNamespace(
        group="g", members=("m",), bank=bank,
        drive=np.ones((1, count)), start=0)
    return SimpleNamespace(
        sources=(SimpleNamespace(banks=(item,)),), n_samples=count)


def test_recompiled_equivalent_bank_continues_and_changed_bank_resets(
        native_lib, monkeypatch):
    monkeypatch.setattr(friction, "_bank_window", lambda *_args: (0, 16, 0))
    renderer = SimpleNamespace(
        native_batch=NativeBatch(native_lib), modal_state={})
    first_bank = _bank()
    friction_batch.render_prepared(
        renderer, _prepared_bank(first_bank), np.zeros(16))
    first_key = next(iter(renderer.modal_state))
    continued = SimpleNamespace(
        native_batch=renderer.native_batch, modal_state={})
    friction_batch.render_prepared(
        continued, _prepared_bank(replace(first_bank)), np.zeros(16))
    assert friction_batch._bank_key(SimpleNamespace(
        group="g", members=("m",), bank=replace(first_bank))) == first_key
    friction_batch.render_prepared(
        renderer, _prepared_bank(replace(first_bank)), np.zeros(16))
    assert set(renderer.modal_state) == {first_key}
    changed = replace(first_bank, frequency_hz=np.array([1200.0]))
    fresh = SimpleNamespace(native_batch=renderer.native_batch, modal_state={})
    friction_batch.render_prepared(
        fresh, _prepared_bank(changed), np.zeros(16))
    changed_key = next(iter(fresh.modal_state))
    assert changed_key != first_key
    friction_batch.render_prepared(
        renderer, _prepared_bank(changed), np.zeros(16))
    assert first_key not in renderer.modal_state
    np.testing.assert_array_equal(
        renderer.modal_state[changed_key], fresh.modal_state[changed_key])


def test_native_chunk_failure_keeps_audio_and_terminal_state_atomic(
        native_lib, monkeypatch):
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 1)
    first = _prepared_bank(_bank()).sources[0].banks[0]
    second = copy(first)
    second.members = ("other",)
    second.bank = replace(first.bank, frequency_hz=np.array([1100.0]))
    prepared = _prepared_bank(first.bank)
    prepared.sources = (SimpleNamespace(banks=(first, second)),)
    native = NativeBatch(native_lib)

    class FailingBatch:
        def __init__(self):
            self.calls = 0

        def run(self, jobs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("second chunk failed")
            return native.run(jobs)

    key = friction_batch._bank_key(first)
    initial = (np.array([0.25]), np.array([-0.5]))
    renderer = SimpleNamespace(
        native_batch=FailingBatch(), modal_state={key: initial})
    audio = np.full(16, 7.0)
    with pytest.raises(friction_batch.FrictionRenderError,
                       match="second chunk failed"):
        friction_batch.render_prepared(renderer, prepared, audio)
    np.testing.assert_array_equal(audio, 7.0)
    assert renderer.modal_state[key] is initial


def test_stateful_device_request_uses_cpu_terminal_state(
        native_lib, monkeypatch):
    def forbidden(*_args):
        pytest.fail("stateful render used device without terminal state")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.forced_device."
        "render_banks_device", forbidden)
    renderer = SimpleNamespace(
        native_batch=NativeBatch(native_lib), modal_state={},
        _stream_fallback_count=0)
    listener = SimpleNamespace(spec=SimpleNamespace(id="mic-0"))
    token = active_listener.set(listener)
    try:
        friction_batch.render_prepared(
            renderer, _prepared_bank(_bank()), np.zeros(16), device=True)
    finally:
        active_listener.reset(token)
    assert renderer.modal_state
    assert renderer._stream_fallback_count == 1
