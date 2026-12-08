"""The observer reader's contract without a GPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.sim.backends.ovrtx_observer import (
    OBSERVER_DELTA_TIME,
    _colour_key,
    render_observer,
)


def test_observer_reader_requires_a_native_renderer() -> None:
    renderer = SimpleNamespace(native=None)
    with pytest.raises(RuntimeError, match="OVRTX"):
        render_observer(
            renderer,
            {"scene": "/SenseTwinObserver/scene"},
            BenchmarkRenderCfg(),
        )


def test_observer_step_is_one_control_interval() -> None:
    assert OBSERVER_DELTA_TIME == pytest.approx(1.0 / 30.0)


def test_colour_key_accepts_a_path_spelling() -> None:
    frame = SimpleNamespace(
        render_vars={
            "/SenseTwinObserver/Vars/LdrColor": object(),
            "Depth": object(),
        }
    )
    assert _colour_key(frame) == "/SenseTwinObserver/Vars/LdrColor"


def test_colour_key_absent_is_none() -> None:
    frame = SimpleNamespace(render_vars={"Depth": object()})
    assert _colour_key(frame) is None
