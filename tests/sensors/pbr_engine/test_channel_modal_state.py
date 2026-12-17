"""Parallel listener channels isolate mutable renderer state."""
from __future__ import annotations

from contextvars import ContextVar
from threading import Barrier, Event

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import channel_dispatch


def test_parallel_channels_do_not_share_mutable_modal_state(monkeypatch):
    renderer = type("Renderer", (), {"modal_state": {"q": 0}})()
    barrier, second_done = Barrier(2), Event()
    plans = []

    class Plan:
        def __init__(self, source_renderer, index):
            self.renderer = source_renderer
            self.index = index

        def reference_metadata(self):
            return {}

        def render(self):
            barrier.wait(timeout=10)
            if self.index == 0:
                assert second_done.wait(timeout=10)
                value = self.renderer.modal_state["q"]
            else:
                self.renderer.modal_state["q"] = 1
                second_done.set()
                value = self.renderer.modal_state["q"]
            return np.array([value]), {}

        def close(self):
            pass

    def channel_plan(source_renderer, _obs, _source_plan):
        plan = Plan(source_renderer, len(plans))
        plans.append(plan)
        return plan

    monkeypatch.setattr(channel_dispatch, "_channel_plan", channel_plan)
    with pytest.raises(RuntimeError, match="different modal states"):
        channel_dispatch._render_parallel(
            renderer, object(), (object(), object()), object(),
            ContextVar("listener"), ContextVar("sources"))
    assert renderer.modal_state == {"q": 0}
