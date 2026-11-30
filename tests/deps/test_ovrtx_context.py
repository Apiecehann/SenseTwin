"""The one context: a recording runtime, so the calls are the measurement.

Split out of ``test_ovrtx_backend.py``, which keeps the backend's own declarations. A second camera adds a product to
the context that exists, every camera is bound on and stepped through its own product, a camera that arrives after
the first frame costs the stage loaded again, and a camera outside ``env_0`` is refused.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("pxr.Usd")  # first: the runtime publishes its own USD plugin paths (docs/01-dependencies §4)
pytest.importorskip("ovrtx")
pytest.importorskip("isaaclab_ov")

from deps.ovrtx_renderer import MultiViewOVRTXRenderer  # noqa: E402

from _ovrtx_scene import (
    ENV_COUNT,
    SCENE_PRODUCT,
    SCENE_REL,
    WRIST_PRODUCT,
    WRIST_REL,
    _RecordingRuntime,
    _spec,
    front,
    runtime,
)


def _pair(front: MultiViewOVRTXRenderer) -> tuple[Any, Any]:
    """The two cameras of ``tests/integration/test_renderer_backends.py``: the wrist mount and the scene mount."""
    return front.create_render_data(_spec(WRIST_REL)), front.create_render_data(_spec(SCENE_REL))


def test_two_cameras_are_one_context_loaded_with_a_product_each(
    front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime
) -> None:
    """The whole point: a second camera adds a product to the context that exists, and does not build another one."""
    wrist, scene = _pair(front)
    front.render(wrist)
    front.render(scene)

    assert len(runtime.contexts) == 1, "the second camera built a second RTX context"
    context = runtime.last
    assert len(context.loaded) == 1, "the one stage was loaded more than once for one camera set"
    scope = context.loaded[0]
    assert scope.startswith("the exported stage"), "the products are appended to the stage this context exports"
    assert 'def RenderProduct "Camera_wrist"' in scope and 'def RenderProduct "Camera_scene"' in scope
    assert scope.count('def Scope "Render"') == 1


def test_every_camera_is_bound_on_its_own_prims(front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime) -> None:
    """One binding is one camera's pose, so the context binds each camera's own prims across the environments."""
    wrist, scene = _pair(front)
    front.render(wrist)
    front.render(scene)

    bound = runtime.last.bound
    assert ("omni:xform", tuple(f"/World/envs/env_{index}/{WRIST_REL}" for index in range(ENV_COUNT))) in bound
    assert ("omni:xform", tuple(f"/World/envs/env_{index}/{SCENE_REL}" for index in range(ENV_COUNT))) in bound


def test_each_camera_is_stepped_through_its_own_product(front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime) -> None:
    """A frame is asked for by product, so a camera's render may not step another camera's product."""
    wrist, scene = _pair(front)
    front.render(wrist)
    front.render(scene)
    front.render(wrist)

    assert runtime.last.stepped == [
        frozenset({WRIST_PRODUCT}),
        frozenset({SCENE_PRODUCT}),
        frozenset({WRIST_PRODUCT}),
    ]


def test_a_camera_arriving_after_the_first_frame_loads_the_context_again(
    front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime
) -> None:
    """One product list is one stage, so a camera that was not there for the load costs another one.

    Rare, and paid knowingly: a run builds every sensor before it steps, so the ordinary case is one load. What must not
    happen is the quiet alternative — a camera whose product is not in the loaded stage, which upstream would find out
    about as a frame that never becomes its own.
    """
    wrist = front.create_render_data(_spec(WRIST_REL))
    front.render(wrist)
    scene = front.create_render_data(_spec(SCENE_REL))
    front.render(scene)

    assert len(runtime.contexts) == 2, "the stage was not loaded again for a camera that arrived later"
    assert "Camera_wrist" in runtime.contexts[1].loaded[0] and "Camera_scene" in runtime.contexts[1].loaded[0]


def test_releasing_a_camera_leaves_the_context_to_the_others(
    front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime
) -> None:
    """Upstream's ``cleanup`` releases the whole renderer whatever it is handed; here the last camera does that."""
    wrist, scene = _pair(front)
    front.render(wrist)
    front.render(scene)
    front.cleanup(wrist)
    assert not runtime.last.destroyed

    front.render(scene)  # the surviving camera is still routed through the same context
    assert len(runtime.contexts) == 1, "one camera's teardown took the other's context with it"
    assert runtime.last.stepped[-1] == frozenset({SCENE_PRODUCT})

    front.cleanup(scene)
    assert runtime.last.destroyed
    assert front._renderer is None and front._context is False, "the last camera left the context alive"


def test_releasing_a_camera_that_never_initialised_is_not_an_error(front: MultiViewOVRTXRenderer) -> None:
    """Upstream passes its own field, which is ``None`` until a camera initialises, and there is nothing to release."""
    front.cleanup(None)
    assert front._cameras == {}


def test_a_camera_outside_the_environment_root_is_refused(front: MultiViewOVRTXRenderer) -> None:
    """``ovrtx`` is handed one environment and clones it, so a camera outside ``env_0`` has no prim to be named by."""
    with pytest.raises(RuntimeError) as refused:
        front.create_render_data(_spec(SCENE_REL, prim="/World/Camera_scene"))
    assert "/World/envs/env_0/" in str(refused.value) and "/World/Camera_scene" in str(refused.value)


def test_stage_edit_reloads_once_and_preserves_both_camera_products(front, runtime):
    wrist, scene = _pair(front)
    front.render(wrist)
    front.invalidate_stage()
    front.render(scene)
    front.render(wrist)
    assert len(runtime.contexts) == 2
    assert "Camera_wrist" in runtime.last.loaded[0]
    assert "Camera_scene" in runtime.last.loaded[0]
    assert runtime.last.stepped == [frozenset({SCENE_PRODUCT}), frozenset({WRIST_PRODUCT})]
