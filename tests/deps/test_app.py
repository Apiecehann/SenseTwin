"""The app host: where a standalone Isaac Sim release is found, and how a run is started inside one.

``isaac_rtx`` is the one backend whose runtime is an *application* rather than a wheel, so this file is about the two
halves that make hosting a run possible without the app being installed by anything: finding it (``ISAACSIM_PATH``, a
release directory) and getting inside it (the release's own interpreter, its launch environment, and Kit started before
the stack is imported). ``docs/01-dependencies`` §11 states the choice; ``tests/hardware/test_renderers.py`` states what
a backend that needs it is refused with, and ``tests/integration/test_isaac_rtx_render.py`` is where a frame is actually
measured — inside an app.

**Nothing here starts an app**, and that is the file's shape rather than an omission: an app takes minutes and a device,
and every rule below is about the environment a restart is built from. So the release is a directory this test makes,
the interpreter is this test's own, and what is asserted is that the child is handed exactly what a Kit launch needs.
The one thing that cannot be faked — that a real release then renders — is why the two halves are separate functions
with a seam between them, and why ``tools/run_task.py`` is where they are called.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from deps import app as app_module
from deps.app import (
    KIT_ARGS,
    MARKER,
    SENSOR_BLOCK,
    AppHost,
    app_host,
    app_python,
    app_running,
    child_environment,
    ensure,
    host_run,
    named_renderers,
)
from deps.pins import APP_ENV


def _release(root: Path, *, version: str = "9.9.9-rc.1+release.deadbeef") -> Path:
    """Makes the directory shape a standalone release has: a ``kit/`` with an interpreter, and a ``VERSION`` file."""
    (root / "kit" / "python").mkdir(parents=True, exist_ok=True)
    interpreter = "python.exe" if sys.platform == "win32" else "python.sh"
    (root / "kit" / "python" / interpreter).write_text("", encoding="utf-8")
    (root / "site").mkdir(exist_ok=True)
    (root / "python_packages").mkdir(exist_ok=True)
    (root / "VERSION").write_text(version + "\n", encoding="utf-8")
    return root


def test_a_release_is_found_by_the_variable_that_names_it(tmp_path: Path) -> None:
    """``ISAACSIM_PATH`` is upstream's own name, and what it has to name is a *release*: a kernel and a version file.

    The three refusals are the three ways a path is named and is not one: unset, a directory with no ``kit/`` (a source
    checkout, a typo, a deleted download), and a directory with no ``VERSION`` to compare against the declaration.
    """
    root = _release(tmp_path / "isaac-sim-standalone-9.9.9")
    assert app_host({}) is None, "nothing named, nothing found"
    assert app_host({APP_ENV: ""}) is None
    assert app_host({APP_ENV: str(tmp_path / "nowhere")}) is None

    plain = tmp_path / "not-a-release"
    plain.mkdir()
    assert app_host({APP_ENV: str(plain)}) is None, "a directory without a kit/ is not a host"
    (plain / "kit").mkdir()
    assert app_host({APP_ENV: str(plain)}) is None, "and one with no VERSION is not comparable to a declaration"

    found = app_host({APP_ENV: str(root)})
    assert found is not None
    assert found.root == root.resolve()
    assert found.version == "9.9.9-rc.1+release.deadbeef", "read verbatim: it is the app's own statement"


def test_the_interpreter_is_the_releases_own_and_its_absence_is_named(tmp_path: Path) -> None:
    """A run is restarted under the release's CPython, which is the only one its kernel can be bootstrapped into."""
    root = _release(tmp_path / "release")
    host = AppHost(root=root, version="9.9.9")
    found = app_python(host)
    assert found.parent.parent == root / "kit"

    (root / "kit" / "python" / found.name).unlink()
    with pytest.raises(FileNotFoundError) as refused:
        app_python(host)
    assert "kit" in str(refused.value) and "standalone release ships one" in str(refused.value)


def test_the_child_environment_is_the_releases_launch_environment(tmp_path: Path) -> None:
    """What ``isaac-sim.bat`` sets, rebuilt, plus the one thing it cannot know: this environment's own packages.

    The release's ``site`` and ``python_packages`` come first because they are what makes ``import isaacsim`` resolve to
    the app rather than to nothing; the running environment's ``site-packages`` comes with them because the app's
    interpreter is the same CPython minor version this environment's wheels were built for, and *carried in its own
    variable* because a directory on ``PYTHONPATH`` is not a site directory — the ``.pth`` files that make this
    environment's editable ``isaaclab*`` installs importable are processed by ``site`` and by nothing else.
    """
    root = _release(tmp_path / "release")
    host = AppHost(root=root, version="9.9.9")
    inherited = str(tmp_path / "elsewhere")
    environment = child_environment(host, {APP_ENV: str(root), "PYTHONPATH": inherited, "PATH": "x"})

    assert environment["CARB_APP_PATH"] == str(root / "kit")
    assert environment["ISAAC_PATH"] == str(root)
    assert environment["EXP_PATH"] == str(root / "apps")
    assert environment[MARKER] == "1", "the restarted process has to know it is the restarted one"
    assert environment["OMNI_KIT_ACCEPT_EULA"] == "YES", "a non-interactive launch cannot answer a prompt"

    entries = environment["PYTHONPATH"].split(os.pathsep)
    assert entries[:2] == [str(root / "site"), str(root / "python_packages")]
    assert inherited in entries, "what the caller already had is kept"
    assert len(entries) == len(set(entries)), "and nothing is listed twice"
    site = environment.get("OSL_HOST_SITE", "")
    assert site and site in entries, "the environment's site directory travels under its own name as well"
    assert Path(site).name == "site-packages"


def test_this_process_is_not_inside_an_app() -> None:
    """The probe is the app's own flag, so it is false where nothing has launched one — which is where the suite runs.

    It is *not* asked of ``carb``, and this is the assertion that keeps that honest: the release's interpreter has the
    kernel's bindings on ``sys.path`` from the moment it starts, so a ``find_spec`` probe reports an application that is
    not there.
    """
    assert app_running() is False
    assert "carb" not in sys.modules or sys.modules["carb"] is not None


def test_host_run_launches_only_in_the_restarted_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """``host_run`` is one call at the top of an entry point, and it does nothing at all in an ordinary process."""
    launched: list[bool] = []
    monkeypatch.setattr(app_module, "launch", lambda **kwargs: launched.append(True))
    host_run("tool.py", [], {})
    assert launched == [], "a run that did not ask for the app is not started inside one"

    host_run("tool.py", [], {MARKER: "1"})
    assert launched == [True], "and the restarted one is"


def test_the_app_is_started_with_the_loop_settings_this_framework_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """What ``launch`` asks Kit for, which is the whole of what this framework contributes to a hosted run's loop.

    The two settings (:data:`deps.app.KIT_ARGS`) are ones a run pays for in every step or in every frame it records:
    the main run loop's rate limit, and the DLSS mode the RTX backend draws through. Both are already what the release's
    own experience files say, so this pins a *request* rather than a behaviour — the point is that a request which lost
    one would leave a run's speed and its pixels decided by whichever experience file a future release happened to ship.

    **A fake ``isaaclab.app`` rather than a real launch**, for the reason this file's docstring gives: an app takes
    minutes and a device, and nothing here starts one. What is asserted is the dictionary ``AppLauncher`` is handed —
    the defaults every tool in this repository launches with, plus the settings — because ``AppLauncher`` turns that
    string into Kit's own command line (``_resolve_kit_args``) and nothing else about the launch is this framework's.
    """
    asked: list[dict[str, object]] = []

    class _Launcher:
        def __init__(self, arguments: dict[str, object]) -> None:
            asked.append(dict(arguments))
            self.app = "an app"

    package = types.ModuleType("isaaclab")
    module = types.ModuleType("isaaclab.app")
    module.AppLauncher = _Launcher  # type: ignore[attr-defined]
    package.app = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab", package)
    monkeypatch.setitem(sys.modules, "isaaclab.app", module)
    monkeypatch.setattr(app_module, "_APP", None)

    assert app_module.launch() == "an app"
    assert asked == [
        {
            "headless": True,
            "enable_cameras": True,
            "livestream": -1,
            "kit_args": " ".join(KIT_ARGS),
        }
    ], "the defaults a run launches with, and the settings this framework states beside them"
    assert set(str(asked[0]["kit_args"]).split()) == {
        "--/app/runLoops/main/rateLimitEnabled=false",
        "--/rtx/post/dlss/execMode=0",
    }, "the rate limit off, and DLSS in its performance mode, spelled as Kit takes them"
    assert app_module._APP == "an app", "and the application is the one this process is now inside"


def test_the_renderer_a_run_names_is_read_from_the_file_it_states_it_in(tmp_path: Path) -> None:
    """Every backend the files name — the block's and each camera entry's — read before anything is built.

    A *scan* rather than a config build is a requirement and not a shortcut: the answer is needed before the framework
    is imported, and building a config imports it. Both spellings of both flags, because both are what ``argparse``
    accepts and a restart that missed one would be a run that silently is not hosted. **Both scopes of the statement**:
    a backend is the block's default *and* a field of each camera entry (`docs/02-tasks` §13), so a sheet whose only
    app-backed backend is stated on one entry has to be hosted just the same — that is the silent failure this scan
    exists to prevent, one scope over.
    """
    for flag in ("--task-config", "--sensor-config"):
        for arguments in ([flag, str(stated := tmp_path / "sheet.yml")], [f"{flag}={stated}"]):
            stated.write_text("task: T\nsensors:\n  renderer: isaac_rtx\n", encoding="utf-8")
            assert named_renderers(arguments) == ("isaac_rtx",), (flag, arguments)

            # The block's own statement first, then each entry's, and a name stated twice is one name.
            stated.write_text(
                "task: T\nsensors:\n  renderer: newton_warp\n  entries:\n"
                "    - {name: wrist, kind: camera}\n"
                "    - {name: scene, kind: camera, renderer: isaac_rtx}\n"
                "    - {name: third, kind: camera, renderer: isaac_rtx}\n",
                encoding="utf-8",
            )
            assert named_renderers(arguments) == ("newton_warp", "isaac_rtx"), (flag, arguments)

            # An entry that names none says nothing, and the block's default is not repeated for it.
            stated.write_text(
                "task: T\nsensors:\n  renderer: isaac_rtx\n  entries:\n    - {name: wrist, kind: camera}\n",
                encoding="utf-8",
            )
            assert named_renderers(arguments) == ("isaac_rtx",), (flag, arguments)

    silent = tmp_path / "silent.yml"
    silent.write_text("task: T\nsensors:\n  projection: perspective\n", encoding="utf-8")
    assert named_renderers(["--task-config", str(silent)]) == (), "no renderer stated is the tracer's default"
    assert named_renderers([]) == (), "and a run that names no file states no renderer either"
    assert named_renderers(["--task-config", str(tmp_path / "gone.yml")]) == (), (
        "a file that cannot be read is `tasks.config_file`'s finding to report, not this scan's to invent"
    )

    # The block a task sheet states its sensors under is `sensors` and only that. This scan read `cameras` once, after
    # the block had been renamed, and the failure was silent in the worst way: the sheet looked right, the run started,
    # and it died inside the config build saying this process is not inside an app.
    stale = tmp_path / "stale.yml"
    stale.write_text("task: T\ncameras:\n  renderer: isaac_rtx\n", encoding="utf-8")
    assert named_renderers(["--task-config", str(stale)]) == (), (
        "a renderer stated under another key is not this run's statement of its backend"
    )


def test_the_block_this_scans_for_is_the_one_the_task_tier_declares() -> None:
    """The seam's one duplicated word, tied to its owner: this module cannot import the task tier, so a test does.

    :func:`named_renderers` runs before the framework is importable, so it reads the block by name rather than through
    ``tasks.cfg.SensorsCfg`` — which makes that spelling the one thing in this seam that can go stale in silence, and it
    did. Imported inside the test so that this module stays ``deps`` and the standard library for everything else.
    """
    from dataclasses import fields

    from tasks.cfg import TaskCfg

    assert SENSOR_BLOCK in {field.name for field in fields(TaskCfg)}, (
        f"this scan reads a {SENSOR_BLOCK!r} block and the task tier declares another name; a rename on one side is an "
        f"app-backed run that is never hosted"
    )


def test_ensure_restarts_only_for_a_run_that_named_an_app_backed_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decision is the run's own statement of its renderer, read from the file it states it in."""
    stated = tmp_path / "sensors.yml"
    stated.write_text("sensors:\n  renderer: isaac_rtx\n", encoding="utf-8")
    traced = tmp_path / "tracer.yml"
    traced.write_text("sensors:\n  renderer: ovrtx\n", encoding="utf-8")

    monkeypatch.setattr(app_module, "app_host", lambda environ=None: AppHost(root=tmp_path, version="9.9.9"))
    monkeypatch.setattr(app_module, "app_python", lambda host: Path(sys.executable))
    ran: list[list[str]] = []
    monkeypatch.setattr(
        app_module.subprocess, "run", lambda argv, **kwargs: ran.append(list(argv)) or _Completed(0)
    )

    ensure(["--task-config", str(traced)], renderers=("isaac_rtx",), script="tool.py")
    ensure([], renderers=("isaac_rtx",), script="tool.py")
    assert ran == [], "a run drawing with a wheel-backed backend does not start inside an application"

    with pytest.raises(SystemExit) as exited:
        ensure(
            ["--task-config", str(stated), "--episodes", "1"],
            renderers=("isaac_rtx",),
            script="tool.py",
        )
    assert ran == [[sys.executable, "tool.py", "--task-config", str(stated), "--episodes", "1"]], (
        "the entry point, run again with its own arguments"
    )
    assert exited.value.code == 0

    # A backend stated on an **entry** is the same statement at the other scope, so a sheet whose block names a
    # wheel-backed backend and whose second camera names the app-backed one is hosted as well: reading the block's field
    # alone would start this run outside the app and lose it inside the config build.
    mixed = tmp_path / "mixed.yml"
    mixed.write_text(
        "sensors:\n  renderer: ovrtx\n  entries:\n    - {name: wrist, kind: camera, renderer: isaac_rtx}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        ensure(["--task-config", str(mixed)], renderers=("isaac_rtx",), script="tool.py")
    assert ran[-1] == [sys.executable, "tool.py", "--task-config", str(mixed)], (
        "an entry's own backend reaches the decision that hosts the run"
    )


def test_ensure_stays_out_of_the_way_when_there_is_no_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A named backend on a machine with no app is ``deps.checks``' finding, not a refusal invented here.

    The failure it produces there names the variable and the route, which is the message a reader needs; a tool that
    raised its own would be a second statement of the same rule, and the one that would go stale.
    """
    stated = tmp_path / "sensors.yml"
    stated.write_text("sensors:\n  renderer: isaac_rtx\n", encoding="utf-8")
    monkeypatch.setattr(app_module, "app_host", lambda environ=None: None)
    monkeypatch.setattr(app_module, "app_python", lambda host: pytest.fail("no release, so no interpreter to find"))
    argv = ["--task-config", str(stated)]
    ensure(argv, renderers=("isaac_rtx",), script="tool.py")  # returns rather than raising
    ensure(argv, renderers=("isaac_rtx",), script="tool.py", environ={MARKER: "1"})  # and the child too


def test_the_restarted_process_is_handed_the_release_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The seam between the two halves, measured: a real child, the real arguments, and the environment it received.

    Nothing about the app is faked except *which* interpreter runs the child — the release's own is this test's — so
    what is asserted is the whole of what a Kit launch is handed: the kernel path, the release path, the accept flag,
    the marker, and a ``PYTHONPATH`` that puts the release first and this environment's site directory last.
    """
    root = _release(tmp_path / "release")
    script = tmp_path / "tool.py"
    written = script.with_suffix(".json")
    script.write_text(
        "import json, os, pathlib, sys\n"
        f"keys = ['CARB_APP_PATH', 'ISAAC_PATH', 'EXP_PATH', {MARKER!r}, 'OMNI_KIT_ACCEPT_EULA', 'OSL_HOST_SITE']\n"
        "pathlib.Path(sys.argv[0]).with_suffix('.json').write_text(\n"
        "    json.dumps({key: os.environ.get(key, '') for key in keys})\n"
        ")\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_module, "app_host", lambda environ=None: AppHost(root=root, version="9.9.9"))
    monkeypatch.setattr(app_module, "app_python", lambda host: Path(sys.executable))

    stated = tmp_path / "sensors.yml"
    stated.write_text("sensors:\n  renderer: isaac_rtx\n", encoding="utf-8")
    argv = ["--task-config", str(stated)]
    with pytest.raises(SystemExit) as exited:
        ensure(argv, renderers=("isaac_rtx",), script=str(script))

    assert exited.value.code == 3, "the child's exit code is the run's, and the parent does not continue"
    seen = json.loads(written.read_text(encoding="utf-8"))
    assert seen["CARB_APP_PATH"] == str(root / "kit") and seen["ISAAC_PATH"] == str(root)
    assert seen[MARKER] == "1" and seen["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert Path(seen["OSL_HOST_SITE"]).name == "site-packages"


class _Completed:
    """The one attribute ``ensure`` reads off a finished child, so a test can take the place of ``subprocess.run``."""

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode
