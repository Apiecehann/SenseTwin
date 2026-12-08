"""The observer reader's contract without a GPU."""

from __future__ import annotations

from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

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


@pytest.mark.parametrize(("outputs", "reason"), [
    (None, "missing product"),
    ({}, "missing product"),
    ({"/product": SimpleNamespace(frames=[])}, "no frames"),
    ({"/product": SimpleNamespace(frames=[SimpleNamespace(render_vars={"Depth": 1})])}, "Depth"),
])
def test_observer_reports_unpublished_colour_after_retries(outputs, reason):
    native = Mock()
    native.step.return_value = outputs
    renderer = SimpleNamespace(native=native, _use_ovstage=False)
    with pytest.raises(RuntimeError, match=rf"/product.*{reason}.*LdrColor.*4 attempts"):
        render_observer(renderer, {"scene": "/product"}, BenchmarkRenderCfg())
    assert native.step.call_count == 4
    native.step.assert_called_with(render_products={"/product"}, delta_time=OBSERVER_DELTA_TIME)


def test_ovstage_reference_camera_and_step_share_ordinals(monkeypatch):
    from sensetwin.envs.sim2real_bench.observer_product import ObserverProducts, attach_observer_products
    from sensetwin.sim.backends import ovrtx_observer

    ovstage = Mock()
    monkeypatch.setitem(sys.modules, "ovstage", ovstage)
    stage, paths, native = Mock(), Mock(), Mock()
    paths.intern_path.return_value = 27
    stage.query_from_path_list.return_value = nullcontext("query")
    renderer = SimpleNamespace(native=native, _use_ovstage=True, _current_ordinal=7,
                               backend=SimpleNamespace(stage=stage, paths=paths))
    products = ObserverProducts("usd", {"scene": "/product"}, {"scene": "/camera"})
    attach_observer_products(renderer, products)
    ovstage.population.add_usd_reference_from_string.assert_called_once_with(stage, "usd", "/SenseTwinObserver")
    ovstage.population.apply_usd_changes.assert_called_once_with(stage, ordinal=7)
    paths.intern_path.assert_called_once_with("/camera")
    paths.create_path_list_from_strings.assert_called_once_with(["/product"])
    paths.destroy_path_list.assert_called_once_with(paths.create_path_list_from_strings.return_value)
    args, kw = stage.write_attribute.call_args
    assert args == ("query", "camera")
    assert kw["ordinal"] == 7 and kw["is_array"] is True
    assert kw["semantic"] == ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID
    assert kw["tensors"].dtype == np.uint64 and kw["tensors"].tolist() == [27]
    stage.write_attribute.return_value.wait.assert_called_once()

    committed = []
    stage.advance_write_floor.side_effect = lambda ordinal: SimpleNamespace(wait=lambda: committed.append(ordinal))
    def step(*, render_products, delta_time, ordinal):
        assert ordinal == committed[-1]
        return {"/product": SimpleNamespace(frames=[SimpleNamespace(render_vars={"LdrColor": 1})])}

    native.step.side_effect = step
    monkeypatch.setattr(ovrtx_observer, "_colour_of", lambda *args: 42)
    assert render_observer(renderer, products.paths, BenchmarkRenderCfg(spp=8)) == {"scene": 42}
    assert committed == [7, 8] and renderer._current_ordinal == 9


def test_legacy_observer_attaches_to_native_renderer():
    from sensetwin.envs.sim2real_bench.observer_product import ObserverProducts, attach_observer_products

    native = Mock()
    renderer = SimpleNamespace(native=native)
    products = ObserverProducts("usd", {"scene": "/product"}, {"scene": "/camera"})
    attach_observer_products(renderer, products)
    native.add_usd_reference_from_string.assert_called_once_with("usd", "/SenseTwinObserver")
    native.write_array_attribute.assert_called_once_with(
        prim_paths=["/product"], attribute_name="camera", tensors=[["/camera"]]
    )


def test_stalled_observer_step_reports_runtime_error():
    from sensetwin.sim.backends.ovrtx_step import _StepStalled

    native = Mock()
    native.step.side_effect = _StepStalled("device timed out")
    with pytest.raises(RuntimeError, match="device timed out"):
        render_observer(SimpleNamespace(native=native), {"scene": "/product"}, BenchmarkRenderCfg())
