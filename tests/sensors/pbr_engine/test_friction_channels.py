"""Packed multi-microphone friction gains and shared mechanical state."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_gains_batch import _listener, _posed_bank
from test_friction_parallel import _fake_prepared
from test_friction_render import _renderer, native_lib
from sensetwin.sensors.audio.pbr_engine.physics import radiation_batch
from sensetwin.sensors.audio.pbr_engine.render import (
    channel_dispatch, friction_batch,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_channels import (
    render_prepared_channels,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    PreparedFrictionRender,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


def _prepared(count, bank_count=2):
    banks = tuple(SimpleNamespace(
        bank=_posed_bank(count, component_count=2),
        drive=np.full((1, count), index + 1.0), start=0,
        group="owner", members=("member",)) for index in range(bank_count))
    return PreparedFrictionRender(
        (SimpleNamespace(banks=banks),), count, {"friction_direct": False})


def _contexts(count, moving):
    first = _listener(count, moving=moving)
    second = replace(first, positions=first.positions + [0.0, 0.2, 0.0])
    return first, second


@pytest.mark.parametrize("moving", [False, True])
def test_two_microphones_share_one_gain_batch_and_match_serial(
        native_lib, monkeypatch, moving):
    count = 24
    prepared = _prepared(count)
    contexts = _contexts(count, moving)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.friction._bank_window",
        lambda *_args: (0, count, 0))
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(tuple(tasks))
        return original(tasks, backend="numpy", **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    renderer = _renderer(native_lib)
    renderer.modal_state = {}
    actual = render_prepared_channels(renderer, prepared, contexts)
    assert len(calls) == 1
    # Two components per microphone, one shared bank.
    assert len(calls[0]) == 4
    for index, context in enumerate(contexts):
        reference = _renderer(native_lib)
        reference.modal_state = {}
        token = active_listener.set(context)
        try:
            expected = np.zeros(count)
            friction_batch.render_prepared(
                reference, _prepared(count), expected)
        finally:
            active_listener.reset(token)
        np.testing.assert_allclose(
            actual[index], expected, rtol=3.0e-13, atol=3.0e-14)
        _same_motion(renderer, reference)


def _same_motion(renderer, reference):
    assert renderer.modal_state.keys() == reference.modal_state.keys()
    for key in renderer.modal_state:
        np.testing.assert_array_equal(
            renderer.modal_state[key], reference.modal_state[key])


def test_packed_gain_auto_failure_is_not_silent(
        native_lib, monkeypatch):
    count = 20
    prepared = _prepared(count, bank_count=1)
    contexts = _contexts(count, True)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.friction._bank_window",
        lambda *_args: (0, count, 0))

    def unavailable():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_device._load_runtime", unavailable)
    renderer = _renderer(native_lib)
    with pytest.raises(RuntimeError, match="backend=warp"):
        render_prepared_channels(renderer, prepared, contexts)


@pytest.mark.gpu
def test_two_microphones_use_one_warp_launch_sequence(
        native_lib, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    count = 24
    prepared = _prepared(count)
    contexts = _contexts(count, True)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.friction._bank_window",
        lambda *_args: (0, count, 0))
    metrics = []
    original = radiation_batch.execute_window

    def measured(tasks, **kwargs):
        values, result = original(tasks, return_metrics=True, **kwargs)
        metrics.append(result)
        return values

    monkeypatch.setattr(radiation_batch, "execute_window", measured)
    render_prepared_channels(_renderer(native_lib), prepared, contexts)
    assert len(metrics) == 1
    assert metrics[0]["backend"] == "warp"
    assert metrics[0]["launch_count"] == 3
    assert metrics[0]["h2d_count"] >= 1
    assert metrics[0]["d2h_count"] == 1


def test_channel_dispatch_prefers_packed_plan(monkeypatch):
    class Plan:
        object_energy = True

        def render_channels(self, contexts):
            return [(np.full(3, index), {"channel": index})
                    for index, _ in enumerate(contexts)]

    def forbidden(*_args):
        raise AssertionError("packed plan entered thread dispatcher")

    monkeypatch.setattr(channel_dispatch, "_render_parallel", forbidden)
    track = SimpleNamespace(contexts=(
        SimpleNamespace(spec=SimpleNamespace(id="a")),
        SimpleNamespace(spec=SimpleNamespace(id="b"))), moving=True)
    obs = SimpleNamespace(n_samples=3)
    channels, meta = channel_dispatch.render_channels(
        object(), obs, track, {}, Plan(), True, object(), object())
    np.testing.assert_array_equal(channels, [[0, 0, 0], [1, 1, 1]])
    assert meta["microphone_ids"] == ["a", "b"]
    assert [item["channel"] for item in meta["channels"]] == [0, 1]
