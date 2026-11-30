"""The module boundary, scanned rather than asserted in prose.

`docs/README.md` states what each module owns, and three of those statements have a shape a scanner can hold. They are
the three this file pins, because they are the ones that were documented in the wrong place once: a camera's frame
reader lived in `visualization/video.py`, the camera's output contract and the tier were in the visualization document,
and the observation group was there with them.

* **A camera is hardware's** — a viewer never imports the tracer, the physics or the device, and hardware never imports
  a viewer.
* **The frame readers are the sensor's** — `frame_buffer`, `frame_rgb` and `frames_from_sensor` are defined in
  `hardware/sensors/camera.py`, and a viewer consumes the reader rather than owning one.
* **The observation group is a task's** — the MDP reads the sensor's buffer directly and imports no viewer.

This is a source scan, not a substitute for the dependency-direction rule `docs/01-dependencies` §1 states for
`deps/**`: that rule is about which modules may import the stack, this one is about which module owns a subject.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FRAMEWORK_MODULES: tuple[str, ...] = (
    "assets",
    "control",
    "deps",
    "export",
    "hardware",
    "logger",
    "policy",
    "recording",
    "runtime",
    "tasks",
    "tools",
    "visualization",
)
"""The modules this repository owns, by top-level import name [-].

Anything else a file imports — `numpy`, `PIL`, `imageio`, `yaml` — is a library rather than a module of this framework,
and no rule here is about libraries.
"""

RENDERER_AND_DEVICE: tuple[str, ...] = ("newton", "warp", "torch", "omni", "pxr")
"""What a viewer may not reach for [-]. `isaaclab*` is refused by prefix as well."""

VIEWER_MAY_IMPORT: tuple[str, ...] = ("visualization", "deps", "hardware.sensors.camera", "hardware.sensors.lens")
"""The framework modules a file under `visualization/` may import, and nothing else.

It draws its own scene through a backend (`deps`), projects a recorded frame or a panel through a lens, and reads a live
frame through the sensor's own reader. It does not import a task, the recording, the export, the runtime or a tool: it is
handed frames and paths, or it draws from state.
"""


def _sources(*directories: str) -> list[Path]:
    """Returns every Python source under the given repository-relative directories, sorted by path."""
    files: list[Path] = []
    for directory in directories:
        files.extend(sorted((ROOT / directory).rglob("*.py")))
    return [path for path in files if "__pycache__" not in path.parts]


def _imported(path: Path) -> set[str]:
    """Returns the dotted names a source file imports, at any depth and in either import form.

    Every `import` in the tree is visited rather than only the module's top-level statements: a library imported inside
    the function that needs it, which is the convention here for a resource (`docs/01-dependencies` §1), is still an
    import of that module.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def _framework_imports(path: Path) -> set[str]:
    """Returns the imports of a source file that are modules of this repository."""
    return {name for name in _imported(path) if name.split(".")[0] in FRAMEWORK_MODULES}


def _allowed_for_a_viewer(name: str) -> bool:
    """Returns whether a viewer may import `name`."""
    return any(name == allowed or name.startswith(f"{allowed}.") for allowed in VIEWER_MAY_IMPORT)


def _relative(path: Path) -> str:
    """Returns a path relative to the repository root, for a failure message."""
    return path.relative_to(ROOT).as_posix()


def test_a_viewer_does_not_import_the_renderer_the_physics_or_the_device() -> None:
    """The tracer, the physics and torch are hardware's; a viewer watches what a run already produced."""
    for path in _sources("visualization"):
        for name in sorted(_imported(path)):
            top = name.split(".")[0]
            assert top not in RENDERER_AND_DEVICE and not top.startswith("isaaclab"), (
                f"{_relative(path)} imports {name}: a camera and its renderer are hardware's "
                f"(docs/04-hardware §4), and a viewer draws a scene through its own backend "
                f"(docs/07-visualization §1)"
            )


def test_a_viewer_imports_no_module_that_would_make_it_a_run() -> None:
    """Watching is fed frames and paths; it does not reach into a task, an archive, an export or a run loop."""
    for path in _sources("visualization"):
        for name in sorted(_framework_imports(path)):
            assert _allowed_for_a_viewer(name), (
                f"{_relative(path)} imports {name}: a viewer may import {', '.join(VIEWER_MAY_IMPORT)} and nothing else "
                f"of this framework (docs/README.md, 'What each module owns')"
            )


def test_hardware_does_not_import_a_viewer() -> None:
    """A camera does not know a viewer: a mount, a lens and a frame are true whether or not anyone looks."""
    for path in _sources("hardware"):
        for name in sorted(_imported(path)):
            assert not name.startswith("visualization"), (
                f"{_relative(path)} imports {name}: hardware produces frames, and who watches them is a caller's "
                f"decision (docs/04-hardware §1)"
            )


def test_the_frame_readers_are_the_sensors_and_a_viewer_consumes_them() -> None:
    """`frame_buffer`, `frame_rgb` and `frames_from_sensor` are one contract, in the module that owns the camera.

    The reader used to live in `visualization/video.py`, which meant the module that watches a run owned the layout of
    what it watched — and that reading a frame is what makes the renderer run.
    """
    camera = ROOT / "hardware" / "sensors" / "camera.py"
    defined = {
        node.name
        for node in ast.parse(camera.read_text(encoding="utf-8")).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"frame_buffer", "frame_rgb", "frames_from_sensor"} <= defined, (
        "the three frame readers are the sensor's own contract and belong in hardware/sensors/camera.py"
    )
    video = ROOT / "visualization" / "video.py"
    assert "def frames_from_sensor" not in video.read_text(encoding="utf-8"), (
        "visualization/video.py consumes the sensor's reader; it does not define one"
    )
    assert "hardware.sensors.camera" in _imported(video), "the recorder reads a live sensor through the sensor's reader"


def test_the_observation_group_is_a_tasks_and_reads_the_sensor_directly() -> None:
    """The MDP puts a frame in an observation, and it does that from the sensor rather than through a viewer."""
    for path in _sources("tasks"):
        for name in sorted(_imported(path)):
            assert not name.startswith("visualization"), (
                f"{_relative(path)} imports {name}: what a frame means to the MDP is a task's decision, and watching one "
                f"is not on its path (docs/02-tasks §3.5)"
            )
    imported = _imported(ROOT / "tasks" / "mdp" / "cameras.py")
    assert "hardware.sensors.camera" in imported, (
        "the camera observation term reads the sensor's own buffer (docs/02-tasks §3.5)"
    )
