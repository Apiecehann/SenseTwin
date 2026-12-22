"""Exercise the IsaacLab preview dispatch path without a native device."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def renderer():
    from sensetwin.sim.backends.ovrtx_renderer import MultiViewOVRTXRenderer
    from sensetwin.sim.backends.ovrtx_step import _BoundedStep

    adapter = MultiViewOVRTXRenderer(SimpleNamespace(async_rendering=False))
    adapter.backend = Mock(renderer=_BoundedStep(Mock(), "", {}))
    adapter._initialized_scene = True
    adapter._visual_material_writer_ref = None
    adapter._render_product_paths = {"scene", "wrist"}
    adapter._use_ovstage = True
    adapter._current_ordinal = 7
    adapter._process_render_products = Mock()
    return adapter


@pytest.mark.parametrize("iterations", [1, 2])
def test_joint_readback_then_observer_only(renderer, monkeypatch, iterations):
    from sensetwin.sim.backends import ovrtx_observer

    submit = renderer.native.step_async
    outputs = [{"preview": object()} for _ in range(iterations)]
    submit.return_value.wait.return_value.fetch.side_effect = outputs
    monkeypatch.setattr(ovrtx_observer, "_missing_colour", lambda *_: None)
    monkeypatch.setattr(ovrtx_observer, "_colour_of", dict.__getitem__)
    cfg = SimpleNamespace(steps_per_frame=lambda: iterations)
    data = [object()]
    with renderer.preview_capture(lambda: {"view": "preview"}, cfg) as frames:
        renderer.render_batch(data)

    renderer._process_render_products.assert_called_once_with(data, outputs[0])
    assert frames == {"view": outputs[-1]["preview"]}
    joint = {"scene", "wrist", "preview"}
    assert submit.call_args_list == [
        call(joint, 1 / 30, ordinal=7),
        call({"preview"}, 1 / 30, ordinal=8),
    ][:iterations]
    floor = renderer.backend.stage.advance_write_floor
    advances = [call(ordinal=7), call(ordinal=8)]
    assert floor.call_args_list == advances[:iterations]
    assert floor.return_value.wait.call_count == iterations


def test_failed_publication_leaves_next_sensor_batch_unmodified(renderer):
    floor = renderer.backend.stage.advance_write_floor
    floor.side_effect = RuntimeError("publication failed")
    with pytest.raises(RuntimeError, match="publication failed"):
        with renderer.preview_capture(lambda: {"view": "preview"}, None):
            renderer.render_batch([object()])

    floor.side_effect = None
    renderer.render_batch([object()])
    renderer.native.step_async.assert_called_once_with(
        {"scene", "wrist"}, 1 / 60, ordinal=7
    )
