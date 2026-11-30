"""The recording stand-in for the RTX runtime, and the placement facts every case beside it is stated about.

``test_ovrtx_backend.py`` was one subject split by what it reads, so the runtime three files answer about lives here
rather than being restated in each: the one context a run's cameras share, the render product each draws through,
and the two mounts the integration file renders. It imports the runtime too, so it keeps ``pxr.Usd`` first for the
reason the test files' own header states, and it is loaded only after the file importing it has asked for the wheel.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import pxr.Usd  # noqa: F401  # before the RTX runtime, and that is the point

from deps.ovrtx_renderer import MultiViewOVRTXRenderer
from isaaclab_ov.renderers import ovrtx_renderer as ovrtx_runtime

WRIST_REL = "Robot/panda_hand/Camera_wrist"
SCENE_REL = "Camera_scene"
WRIST_PRIM = f"/World/envs/env_0/{WRIST_REL}"
SCENE_PRIM = f"/World/envs/env_0/{SCENE_REL}"
WRIST_PRODUCT = "/Render/Camera_wrist"
SCENE_PRODUCT = "/Render/Camera_scene"

ENV_COUNT = 2
"""Environments the specs below carry [-] — more than one, so a product's tiles are read as more than one camera prim."""


# The one context: a recording runtime, so the calls are the measurement.


class _Operation:
    """An ovrtx operation that has already finished, so a bounded step's wait and fetch both answer."""

    def __init__(self, products: dict[str, Any]) -> None:
        self._products = products

    def wait(self, timeout_ns: int | None = None) -> Any:
        return self

    def fetch(self, timeout_ns: int | None = None) -> Any:
        return self._products


class _Binding:
    """An attribute binding, which is only ever unbound on the way out."""

    def __init__(self) -> None:
        self.unbound = 0

    def unbind(self) -> None:
        self.unbound += 1


class _Context:
    """Stands where the one ``ovrtx.Renderer`` this backend is stands, so the routing can be read as a list of calls.

    ``step_async`` answers with an operation that has already finished and with an **empty** frame list, which is the
    one thing this stand-in does not model: a frame is ``tests/integration/test_renderer_backends.py``'s measurement.
    """

    def __init__(self) -> None:
        self.destroyed = False
        self.loaded: list[str] = []
        self.bound: list[tuple[str, tuple[str, ...]]] = []
        self.bindings: list[_Binding] = []
        self.stepped: list[frozenset[str]] = []

    def destroy(self):
        self.destroyed = True

    def open_usd_from_string(self, text: str) -> None:
        self.loaded.append(text)

    def bind_attribute(self, prim_paths: Any, attribute_name: str, **kwargs: Any) -> _Binding:
        self.bound.append((attribute_name, tuple(prim_paths)))
        binding = _Binding()
        self.bindings.append(binding)
        return binding

    def write_attribute(self, **kwargs: Any) -> None:
        pass

    def step_async(self, render_products: Any, delta_time: float) -> _Operation:
        self.stepped.append(frozenset(render_products))
        return _Operation({product: SimpleNamespace(frames=[]) for product in render_products})

    def remove_usd(self, handle: Any) -> Any:
        return handle


class _RecordingRuntime:
    """The ``ovrtx.Renderer`` a config is turned into, as the list of contexts it built."""

    def __init__(self) -> None:
        self.contexts: list[_Context] = []

    def __call__(self, config: Any) -> _Context:
        context = _Context()
        self.contexts.append(context)
        return context

    @property
    def last(self) -> _Context:
        """The context the last build returned, which is the one a run's cameras are drawing through."""
        return self.contexts[-1]


def _spec(rel_path: str, *, prim: str | None = None) -> Any:
    """One camera's render spec: the fields this backend reads, and nothing about a stage."""
    return SimpleNamespace(
        camera_prim_paths=(prim,) if prim else tuple(f"/World/envs/env_{i}/{rel_path}" for i in range(ENV_COUNT)),
        camera_path_relative_to_env_0=rel_path,
        num_instances=ENV_COUNT,
        device="cuda:0",
        cfg=SimpleNamespace(width=64, height=48, data_types=["rgb"], isp_cfg=None),
    )


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> _RecordingRuntime:
    """Puts a recording runtime where the vendored constructor builds its one context, and no GPU in the path."""
    recording = _RecordingRuntime()
    monkeypatch.setattr(ovrtx_runtime, "Renderer", recording)
    return recording


@pytest.fixture()
def front(runtime: _RecordingRuntime, monkeypatch: pytest.MonkeyPatch) -> MultiViewOVRTXRenderer:
    """The backend over that runtime, with the stage export stubbed and the stage already prepared.

    The export is the vendored preparation's own and it needs a USD stage, which this file has none of. Everything else
    on the load path — the one context, the scope it is loaded with, the bindings, the products stepped — is the code
    under test.
    """
    backend = MultiViewOVRTXRenderer(
        cfg=SimpleNamespace(log_level="error", log_file_path="ovrtx_renderer.log", use_ovrtx_cloning=False)
    )
    monkeypatch.setattr(backend, "_export_stage", lambda: "the exported stage")
    backend.prepare_stage(None, ENV_COUNT)
    return backend
