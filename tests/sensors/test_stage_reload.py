"""Rebuilding the cameras that read an RTX scene after a stage edit."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any


class _Renderer:
    def __init__(self, events: list[str], loaded: bool = True) -> None:
        self.events = events
        self.is_loaded = loaded
        self.export_epoch = 0
        self.closes = 0

    @contextmanager
    def reload_scope(self):
        self.events.append("hold")
        yield

    def close(self) -> None:
        self.events.append("close")
        self.closes += 1
        self.is_loaded = False


class _Context:
    def __init__(self, events: list[str], renderer: _Renderer) -> None:
        self.events = events
        self.renderer = renderer
        self.resets = 0

    def get_renderer(self, cfg: Any) -> _Renderer:
        return self.renderer

    def reset_stage_prepare_flag(self) -> None:
        self.events.append("reset-flag")
        self.resets += 1


class _Camera:
    def __init__(
        self,
        events: list[str],
        renderer: Any,
        *,
        initialized: bool = True,
        backend: str = "ovrtx",
    ) -> None:
        self.events = events
        self.cfg = SimpleNamespace(
            renderer_cfg=SimpleNamespace(renderer_type=backend)
        )
        self._renderer = renderer
        self.is_initialized = initialized

    def _invalidate_initialize_callback(self, event: Any) -> None:
        self.events.append("invalidate")
        self.is_initialized = False

    def _initialize_callback(self, event: Any) -> None:
        self.events.append("initialize")
        self.is_initialized = True

    def update(self, dt: float) -> None:
        self.events.append("update")

    @property
    def data(self) -> Any:
        self.events.append("data")
        return SimpleNamespace()


class _Scene:
    def __init__(self, sensors: dict[str, Any], context: _Context) -> None:
        self.sensors = sensors
        self.sim = SimpleNamespace(render_context=context)

    def __getitem__(self, name: str) -> Any:
        return self.sensors[name]


def _env(sensors: dict[str, Any], context: _Context) -> Any:
    return SimpleNamespace(scene=_Scene(sensors, context))


def _rebuild_steps(events: list[str]) -> list[str]:
    steps = {"hold", "invalidate", "close", "reset-flag", "initialize",
             "update", "data"}
    return [event for event in events if event in steps]


def test_refresh_rebuilds_the_scene_and_its_cameras() -> None:
    from sensetwin.sensors.vision.stage_reload import refresh_stage_views

    events: list[str] = []
    renderer = _Renderer(events)
    context = _Context(events, renderer)
    camera = _Camera(events, renderer)
    env = _env({"camera_scene": camera}, context)

    refresh_stage_views(env)

    assert _rebuild_steps(events) == [
        "hold",
        "invalidate",
        "close",
        "reset-flag",
        "initialize",
        "update",
        "data",
    ]
    assert context.resets == 1
    assert camera.is_initialized is True


def test_a_camera_that_was_never_initialized_is_left_alone() -> None:
    from sensetwin.sensors.vision.stage_reload import refresh_stage_views

    events: list[str] = []
    renderer = _Renderer(events)
    context = _Context(events, renderer)
    ready = _Camera(events, renderer)
    idle = _Camera(events, renderer, initialized=False)
    env = _env({"camera_scene": ready, "camera_wrist": idle}, context)

    refresh_stage_views(env)

    assert events.count("invalidate") == 1
    assert events.count("initialize") == 1
    assert idle.is_initialized is False


def test_one_scene_is_rebuilt_once_for_every_camera_reading_it() -> None:
    from sensetwin.sensors.vision.stage_reload import refresh_stage_views

    events: list[str] = []
    renderer = _Renderer(events)
    context = _Context(events, renderer)
    env = _env(
        {
            "camera_scene": _Camera(events, renderer),
            "camera_wrist": _Camera(events, renderer),
        },
        context,
    )

    refresh_stage_views(env)

    assert renderer.closes == 1
    assert events.count("invalidate") == 2
    assert events.count("initialize") == 2


def test_a_scene_that_is_not_loaded_is_not_touched() -> None:
    from sensetwin.sensors.vision.stage_reload import refresh_stage_views

    events: list[str] = []
    renderer = _Renderer(events, loaded=False)
    context = _Context(events, renderer)
    env = _env({"camera_scene": _Camera(events, renderer)}, context)

    refresh_stage_views(env)

    assert events == []
    assert context.resets == 0


def test_a_tracer_camera_has_no_scene_to_rebuild() -> None:
    from sensetwin.sensors.vision.stage_reload import refresh_stage_views

    events: list[str] = []
    renderer = _Renderer(events)
    context = _Context(events, renderer)
    camera = _Camera(events, renderer, backend="newton_warp")
    env = _env({"camera_scene": camera}, context)

    refresh_stage_views(env)

    assert events == []


def test_stage_renderer_answers_for_the_view_it_renders() -> None:
    from sensetwin.sensors.vision.stage_reload import stage_renderer

    events: list[str] = []
    renderer = _Renderer(events)
    context = _Context(events, renderer)
    env = _env(
        {
            "camera_scene": _Camera(events, renderer),
            "camera_wrist": _Camera(events, renderer, backend="newton_warp"),
        },
        context,
    )

    assert stage_renderer(env, ("scene",)) is renderer
    assert stage_renderer(env, ("wrist",)) is None
    assert stage_renderer(env, ("wrist", "scene")) is renderer
