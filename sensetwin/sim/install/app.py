"""The Isaac Sim application as a **host**: where it is, and how a run that draws through it gets inside it.

Module 01's app half. ``hardware/sensors/renderers.py`` names the backends this tier carries and
:mod:`deps.ovrtx_renderer` owns the one whose runtime is a library; this module owns the one whose runtime is an
*application*, and an application is a different shape of dependency from every other pin in the table
(``docs/01-dependencies`` §11).

**Why the app is a directory and not a distribution.** ``isaaclab`` declares
``isaacsim[all,extscache]==6.0.1.0``, and installing that bundle into this environment is not possible beside this
stack: measured with ``uv pip install --dry-run``, the requirement resolves **149** packages and would uninstall
**41** - among them ``torch 2.14.0+cu132``, which it replaces with PyPI's default wheel at **2.11.0**, a build that
sees no CUDA device at all. The same pass would drop ``numpy`` 2.5.3 to 2.3.1, ``scipy`` 1.18.1 to 1.17.0 and both
model converters to versions older than the ones this framework calls. So the app is not installed here; it is
*downloaded* as a standalone release and pointed at, which is what Isaac Lab's own ``ISAACSIM_PATH`` convention names
and what this module reads.

**Two halves, and they run in two different processes.** The app is a Kit application, so it has to be launched before
the stack is imported (Kit's own rule: an ``omni``/``carb`` import before ``SimulationApp`` is a bootstrapping error), and
it has to be launched *by its own interpreter* - the standalone ships a CPython that the app's kernel bootstraps from
``kit/python``, and that kernel cannot be bootstrapped into a different environment's interpreter. So a run that names an
app-backed renderer **restarts itself inside the app**:

* :func:`ensure` is the entry point's first half, called once the run's own configuration is resolved and before
  anything is built. It runs the entry point again under the app's interpreter when the run's rendering paths include
  :data:`deps.pins.PATH_ISAAC_SIM` and this process is not already inside it, and then ends *this* process with the
  child's exit code so a caller sees one run rather than two.
* :func:`host_run` is the second half, called at the *top* of the entry point's module - before the stack is imported -
  and it is what makes the restarted process a Kit one: it launches the app when :data:`MARKER` says this process is the
  restart.

Anything that needs no app is unaffected: both halves return without importing anything the framework does not already
have, so a Warp-tracer run on a box with no app pays for two ``os.environ`` reads and nothing else.
"""

from __future__ import annotations

import builtins
import os
import site
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from sensetwin.sim.install.pins import APP_ENV

__all__ = [
    "APP_ENV",
    "KIT_ARGS",
    "MARKER",
    "SENSOR_BLOCK",
    "AppHost",
    "app_host",
    "app_python",
    "app_running",
    "child_environment",
    "ensure",
    "host_run",
    "launch",
    "named_renderers",
]

MARKER = "OSL_ISAACSIM_HOST"
"""The environment variable that says this process *is* the restarted one, and must launch the app [-].

Set by :func:`ensure` on the way into the restart and read by :func:`host_run`. It is an environment variable rather
than an argument because the restart has to be invisible to the entry point: the tool is re-executed with exactly the
arguments it was given, so where the decision was made is not something the new process could otherwise know.
"""

HOST_SITE = "OSL_HOST_SITE"
"""The environment variable that carries this environment's ``site-packages`` into the restarted process [-].

**A directory on ``PYTHONPATH`` is not a site directory, and the difference is the whole of this variable.** Every
``isaaclab*`` package in this environment is an *editable* install, and an editable install works by a ``.pth`` file
whose single line imports a finder module; ``.pth`` files are processed by ``site`` when an interpreter starts and by
nothing else — so a child that is merely told about the directory on ``PYTHONPATH`` cannot import ``isaaclab_physx`` at
all (measured: the restarted process reached the framework and failed on exactly that import). :func:`host_run` reads
this variable and gives the directory to :func:`site.addsitedir`, which is the standard library's own answer to
"process this directory's ``.pth`` files, now".
"""

KIT_ARGS: tuple[str, ...] = (
    "--/app/runLoops/main/rateLimitEnabled=false",
    "--/rtx/post/dlss/execMode=0",
)
"""The Kit command-line settings every app-hosted run is started with [-].

**Both are already what the app boots with** — the release's Isaac Lab experience files set the same two values — so
this changes no measurement today. It is stated here so that neither is a *third party's* default: the first turns off
the main run loop's rate limit, which serves at most one ``app.update()`` per tick and therefore binds a loop whose
iteration is *shorter* than a tick and cannot bind one that is longer; the second keeps DLSS in its performance mode,
which is a property of every frame this framework records rather than of a session. A release or a stack that changed
either value would otherwise throttle every app-hosted run, or redraw its frames through another DLSS mode, in silence.

Timing ``app.update()`` in a headless app-hosted process reads the limiter's own cost: **4.8 ms** an update as the app
boots (the frequency this box's release carries is **120 Hz**, and it is inert while the limit is off) against
**15.2 ms** with the limit forced on — while the same process's control step costs **1.44 s** (``docs/04-hardware``
§10.3 measures that run at 0.69 steps/s). So the limiter is not what an app-hosted run waits on, and it is the whole of
the clock for a loop that pumps it with nothing in it.

``AppLauncher`` takes these as one space-separated string (``_resolve_kit_args``), which is the form :func:`launch`
hands it, and the request is pinned by ``tests/deps/test_app.py`` — a release that stopped honouring it, or a change that
dropped one, is a failing test rather than a slower run.
"""

_VERSION_FILE = "VERSION"
"""The file a standalone release states its own version in [-], e.g. ``6.1.0-rc.26+release.49347.2d230af4.gl``."""

_KIT_DIRECTORY = "kit"
"""The directory that proves a path is a standalone *release* rather than some other kind of Isaac Sim checkout [-].

Its ``kit/`` holds the kernel (``kit.exe``, ``kernel/``) and the interpreter the app is launched by, which is what
:func:`app_python` needs, so a directory without it is not a host however it is named.
"""

_WINDOWS_PYTHON = ("kit", "python", "python.exe")
"""Where the standalone's interpreter is, relative to the release root, on Windows [-]."""

_UNIX_PYTHON = ("kit", "python", "python.sh")
"""The same on Linux [-]. Named here so a run on either platform fails with a message rather than a path error."""

_APP: Any = None
"""The application :func:`launch` started in this process, or ``None`` [-].

Kept because the kernel's own flag is set by *any* ``SimulationApp`` construction and this framework's answer should
include the one it started itself, whether or not that flag survives what the app does to the interpreter afterwards.
"""


@dataclass(frozen=True, slots=True)
class AppHost:
    """A standalone Isaac Sim release, as a thing a run can be started inside.

    Attributes:
        root: The release directory, e.g. ``C:/isaac-sim-standalone-6.1.0-windows-x86_64``.
        version: What the release's own ``VERSION`` file says, read verbatim — a standalone version is not a
            distribution version and is deliberately not normalized here (``deps.facts`` is what compares one).
    """

    root: Path
    version: str


def app_host(environ: Mapping[str, str] | None = None) -> AppHost | None:
    """Returns the standalone release ``ISAACSIM_PATH`` names, or ``None`` when there is not one.

    The answer is ``None`` rather than an exception for two different situations, and both are ordinary: a machine that
    renders with the Warp tracer or with ``ovrtx`` has never set the variable, and a machine whose variable points at
    something that is not a release (a source checkout, a deleted directory, a typo) has no usable app either. A caller
    that needs the difference reads the directory itself; a caller that only asks "may I launch one" reads this.

    Args:
        environ: The environment to read. ``None`` reads the process's own.

    Returns:
        The host, or ``None`` when nothing usable is named.
    """
    source = os.environ if environ is None else environ
    named = str(source.get(APP_ENV, "")).strip()
    if not named:
        return None
    root = Path(named).expanduser()
    if not (root / _KIT_DIRECTORY).is_dir():
        return None
    version_file = root / _VERSION_FILE
    if not version_file.is_file():
        return None
    try:
        version = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not version:
        return None
    return AppHost(root=root.resolve(), version=version)


def app_python(host: AppHost) -> Path:
    """Returns the interpreter a run is restarted under to be hosted by `host`.

    The release's **own** CPython, not this environment's: the app's kernel is bootstrapped from ``kit/python`` and
    cannot be bootstrapped into an interpreter that lives somewhere else, which is the whole reason
    :func:`ensure` restarts the process rather than importing the app in place.

    Args:
        host: The release.

    Returns:
        The interpreter's path.

    Raises:
        FileNotFoundError: If the release has no interpreter where both platforms put one. A release missing it is a
            broken download, and the message names the file that is not there rather than failing inside ``execv``.
    """
    parts = _WINDOWS_PYTHON if os.name == "nt" else _UNIX_PYTHON
    found = host.root.joinpath(*parts)
    if not found.exists():
        raise FileNotFoundError(
            f"the Isaac Sim release at {host.root} has no interpreter at {found.relative_to(host.root)}; "
            f"a standalone release ships one under kit/python"
        )
    return found


def child_environment(host: AppHost, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Returns the environment a run is restarted with, which is what makes the app's interpreter find everything.

    **This is the release's own launch environment, rebuilt.** ``isaac-sim.bat`` sets ``CARB_APP_PATH``, ``ISAAC_PATH``
    and ``EXP_PATH`` and calls ``setup_python_env.bat`` to put the release's ``site/`` on ``PYTHONPATH``; a restart that
    only swapped the interpreter would import the app's package and then fail to find its kernel, so all four are
    rebuilt here — plus the one thing the batch file cannot know about, which is that *this* framework and *this*
    environment's third-party stack have to be importable by the app's interpreter too.

    The framework's own environment is passed through rather than reconstructed: platform wheels are keyed to the
    interpreter's minor version, and the app's CPython is the same one this environment's packages were built for, so
    the environment's ``site-packages`` is the right place to import ``torch``, ``warp`` and ``newton`` from. That is
    also why the restart keeps the rest of the environment as it found it.

    Args:
        host: The release being started inside.
        environ: The environment to build from. ``None`` reads the process's own.

    Returns:
        The environment for the restarted process, ready for ``os.execve``.
    """
    source = dict(os.environ if environ is None else environ)
    root = host.root
    kit = root / _KIT_DIRECTORY
    source["CARB_APP_PATH"] = str(kit)
    source["ISAAC_PATH"] = str(root)
    source["EXP_PATH"] = str(root / "apps")
    source[MARKER] = "1"
    source["OMNI_KIT_ACCEPT_EULA"] = source.get("OMNI_KIT_ACCEPT_EULA", "YES")

    parts: list[str] = [str(root / "site"), str(root / "python_packages")]
    parts.extend(entry for entry in str(source.get("PYTHONPATH", "")).split(os.pathsep) if entry)
    environment_site = _environment_site_packages()
    if environment_site is not None:
        parts.append(str(environment_site))
        source[HOST_SITE] = str(environment_site)
    seen: list[str] = []
    for part in parts:
        if part and part not in seen:
            seen.append(part)
    source["PYTHONPATH"] = os.pathsep.join(seen)
    return source


def _environment_site_packages() -> Path | None:
    """Returns the running environment's ``site-packages``, or ``None`` when it cannot be found.

    Found from ``sys.path`` rather than from ``sysconfig``, because the question is not "where would a package go" but
    "where are the packages this process is importing from", and the two differ under a conda environment on Windows.
    """
    for entry in sys.path:
        candidate = Path(entry)
        if candidate.name == "site-packages" and candidate.is_dir():
            return candidate
    return None


def app_running() -> bool:
    """Returns whether this process is inside a running Kit application.

    Asked of the application's **own record of itself**, and of nothing that this framework could make true by
    accident. ``ISAACSIM_APP_LAUNCHED`` is set by ``SimulationApp.__init__`` (the app's own flag, and the one its
    exception handler reads to decide whether to print the "imports after the app" warning), so it is exactly the
    question; :data:`_APP` adds the application :func:`launch` started, and the last check looks at
    ``omni.kit.app`` only if something has *already imported it* — which costs a dictionary lookup and, deliberately,
    imports nothing: an ``omni`` import in a process that has not started an application is the bootstrapping error
    this module exists to avoid, so this function must never cause one.

    **Not asked of ``carb``**, which was the first attempt and is wrong: the release's own interpreter has the kernel's
    bindings on ``sys.path`` from the moment it starts, so ``carb`` is importable in a process with no application —
    measured, a restarted process reported itself already inside the app at ``0.0 s`` and then failed on the first
    import the app would have provided.
    """
    if getattr(builtins, "ISAACSIM_APP_LAUNCHED", False) or _APP is not None:
        return True
    module = sys.modules.get("omni.kit.app")
    if module is None:
        return False
    try:
        return module.get_app() is not None
    except Exception:  # noqa: BLE001 - a kernel that will not answer is not a running application
        return False


def launch(*, headless: bool = True, cameras: bool = True, livestream: int = -1) -> Any:
    """Starts the Isaac Sim application in this process and returns it.

    **The one place this framework starts an app.** ``AppLauncher`` is Isaac Lab's own front for
    ``isaacsim.SimulationApp`` and is used rather than the class it wraps, because it is what turns ``cameras`` into the
    experience file and the ``--enable_cameras`` flag the RTX renderer refuses to run without
    (``isaaclab_physx.renderers.IsaacRtxRenderer.__init__`` reads ``/isaaclab/cameras_enabled`` and raises when it is
    unset).

    Deliberately **not idempotent in the cheap direction**: a caller that may already be inside an app asks
    :func:`app_running` first, because starting a second Kit application in one process is not something the kernel
    supports and the failure it produces is not one a reader could act on.

    The application is started with :data:`KIT_ARGS` as Kit's own command-line settings, so that the loop's rate limit
    and the DLSS mode a run draws through are this framework's statement rather than an experience file's accident.

    Args:
        headless: Whether to start without a window. ``True`` is the only mode this framework's tools use; a viewer is
            :mod:`visualization`'s business and is attached to a run rather than to its host.
        cameras: Whether to enable camera sensors. Required by the RTX backend, and the reason a run that draws through
            an app states it here rather than leaving it to an experience file.
        livestream: Kit's livestream port, or ``-1`` for none. Passed explicitly because ``AppLauncher`` reads the
            corresponding environment variable when the value is its default, and a machine with ``LIVESTREAM`` set
            would otherwise start a server this framework never mentions.

    Returns:
        The ``isaacsim.SimulationApp`` the launcher started.
    """
    global _APP

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        {
            "headless": bool(headless),
            "enable_cameras": bool(cameras),
            "livestream": int(livestream),
            "kit_args": " ".join(KIT_ARGS),
        }
    )
    _APP = launcher.app
    return _APP


SENSOR_BLOCK: str = "sensors"
"""The key a task config states its sensors — and so its renderer — under [-].

The block :class:`tasks.cfg.SensorsCfg` becomes, spelled as a string because the scan that reads it runs **before this
framework is importable**: :func:`named_renderers` answers which backends a run named, and that answer decides whether
the process is started again inside an application, so it cannot wait for the task tier. The name is therefore the one
word duplicated across the seam, and the reason it is a constant rather than a literal at the call site: the block was
renamed from ``cameras`` once, this scan was not, and every ``renderer: isaac_rtx`` sheet silently stopped being hosted
— ``tests/deps/test_app.py`` pins both the name it reads and the name the task tier declares.
"""


def named_renderers(argv: Sequence[str]) -> tuple[str, ...]:
    """Returns every renderer a run's own command line names [-], in the order the files state them.

    **A scan, not a config build**, and that is forced rather than convenient: the answer is needed *before the
    framework is imported* — that is the whole of what the restart is — so it cannot go through
    ``tasks.config_file``, which imports the stack. What a run can say is written in two files, so those two are read
    for one key: the ``sensors`` block's ``renderer`` (:data:`SENSOR_BLOCK`, ``docs/02-tasks`` §13) and the ``renderer``
    of every entry of that block, because a backend is a **per-entry** statement there. A run whose two cameras name two
    backends is hosted if *either* of them needs an application, which is why this answers a list of names rather than
    one.

    **The limit is stated rather than hidden.** A *task class* that named an app-backed renderer is not seen here,
    because a class is only reachable by importing it. No task in this repository does — the tier's default is the Warp
    tracer and every RTX run states its backend in a file — and the failure is not silent: such a run is refused by
    :func:`sensetwin.sensors.renderers.renderer_cfg_for` with the app route and the way to state one.

    Args:
        argv: The command line, without the program name.

    Returns:
        The names the files state, the block's own first, without repeats; empty when nothing this reads names one.
    """
    import yaml  # a declared pin, imported here so that `import deps.app` stays standard library only

    named: list[str] = []
    for flag in ("--task-config", "--sensor-config"):
        path = _flag_value(argv, flag)
        if path is None:
            continue
        try:
            document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            # A file that cannot be read or parsed is the tool's finding to report, with the message that says which
            # file and why; answering "no renderer named" here leaves that message to be the one a reader sees.
            continue
        block = document.get(SENSOR_BLOCK) if isinstance(document, dict) else None
        if not isinstance(block, dict):
            continue
        entries = block.get("entries")
        stated = [block.get("renderer"), *(item.get("renderer") for item in (entries or ()) if isinstance(item, dict))]
        for name in stated:
            if name and str(name) not in named:
                named.append(str(name))
    return tuple(named)


def _flag_value(argv: Sequence[str], flag: str) -> str | None:
    """Returns the value of ``--flag VALUE`` or ``--flag=VALUE`` in an argument list, or ``None``.

    Both spellings, because both are what ``argparse`` accepts and a restart that only understood one would be a run
    that silently is not hosted.
    """
    parts = [str(part) for part in argv]
    for index, part in enumerate(parts):
        if part == flag and index + 1 < len(parts):
            return parts[index + 1]
        if part.startswith(f"{flag}="):
            return part[len(flag) + 1 :]
    return None


def ensure(
    argv: Sequence[str],
    *,
    renderers: Sequence[str],
    script: str,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Runs this entry point again inside the app when the run names a backend that needs one.

    The entry point's first half, and it has to be called before the run's own configuration is *built* rather than
    after: a task config resolves its renderer while it is being constructed, so the refusal this avoids fires inside
    that construction — measured, which is why the decision is read off the command line
    (:func:`named_renderers`) and no further.

    **A child process rather than ``os.execve``**, and that is a measured choice rather than a preference: replacing
    this process with the app's interpreter raises an access violation on Windows (exit ``0xC0000005``, in a run whose
    host and interpreter had both been resolved correctly), where starting that interpreter as a child and propagating
    its exit code does not. The cost is one waiting process; what it buys is that the exit code a caller sees is the
    run's own and that the app's shutdown is complete before this process ends.

    Three situations are not a restart, and all three return: a run that names no app-backed backend, a process that is
    already inside the app (it was started by the release itself, or this has already run once), and a machine that
    named one but has no release to start inside — which is left to :func:`deps.checks` to report, because a tool that
    refused here would have to invent the finding the seam already produces.

    Args:
        argv: The command line, without the program name.
        renderers: The backends whose runtime is an application, by name
            (``sensetwin.sensors.renderers.APP_BACKED_RENDERERS``). Passed in rather than looked up, because the tier
            that owns those names sits *above* this module and the seam runs one way.
        script: The entry point to run again, as a path.
        environ: The environment to read and build from. ``None`` reads the process's own.

    Raises:
        SystemExit: With the hosted process's exit code, once it has finished. Always, when a restart happened — the
            entry point does not continue in this process.
        FileNotFoundError: If the release that must host the run has no interpreter (``app_python``).
    """
    if app_running() or str((environ or os.environ).get(MARKER, "")):
        return
    named = named_renderers(argv)
    if not {str(name) for name in renderers}.intersection(named):
        return
    host = app_host(environ)
    if host is None:
        return
    interpreter = app_python(host)
    completed = subprocess.run(
        [str(interpreter), str(script), *[str(part) for part in argv]],
        env=child_environment(host, environ),
        check=False,
    )
    raise SystemExit(completed.returncode)


def host_run(script: str, argv: Sequence[str], environ: Mapping[str, str] | None = None) -> None:
    """Launches the app when this process is the restarted one, and does nothing otherwise.

    The entry point's second half, called **before the stack is imported** — Kit's rule, not this module's: an
    ``omni``/``carb`` import in a process that has not started an application is a bootstrapping error, and this
    framework imports ``isaaclab`` (and through it ``pxr``) at module level. That placement is the whole reason the
    restart is invisible to a tool: one call at the top of the module, and a run hosted by an app is a run whose
    ``import`` statements are ordinary ones.

    It is also where :data:`HOST_SITE` is turned back into a site directory, before the app is started and therefore
    before anything the environment's own ``.pth`` files provide is imported.

    Args:
        script: The entry point being run, as a path. Recorded nowhere; it names this process in the app's log.
        argv: What it was given. Recorded nowhere, for the same reason.
        environ: The environment to read. ``None`` reads the process's own.
    """
    del script, argv
    source = os.environ if environ is None else environ
    if not str(source.get(MARKER, "")):
        return
    inherited = str(source.get(HOST_SITE, ""))
    if inherited:
        # Unconditionally, and *because* the directory is already on `sys.path` from the restart's `PYTHONPATH`: what
        # is missing is not the path entry but the `.pth` files it holds, and `addsitedir` is what reads them.
        site.addsitedir(inherited)
    if app_running():
        return
    launch()
