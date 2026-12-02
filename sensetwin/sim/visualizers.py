"""Visualizer backend selection for live simulation runs.

Design: ``docs/07-visualization``. That document is emphatic about what can and cannot be checked before
boot, and this module takes it at its word:

* **Watching a run needs no app.** The three backends here are all served by this process — one opens a native window,
  two serve over HTTP — and none of them needs a Kit app, a viewport or a renderer. ``viser`` is the one that works
  through a browser.
* **A visualizer is a *profile* decision, not a debugging afterthought.** ``is_rendering`` is read once per step and
  decides whether ``sim.render()`` is called at all (``07-visualization.md`` §4); the warp env's step already honours
  it, so selecting a backend here is the whole of the change needed to make a run visible.
* **"It did not crash" is not evidence it drew anything.** Configuring a visualizer through the config tree *logs and
  skips* a backend that will not import, where an explicit selection *raises*; so this module builds the config
  explicitly and :func:`viewer_url` reports the address to open, rather than leaving a run to look healthy while
  nothing is being drawn.
"""

from __future__ import annotations

import sys
from typing import Any

from sensetwin.sim.backends import NewtonVisualizerCfg, RerunVisualizerCfg, ViserVisualizerCfg

__all__ = [
    "FRAMING",
    "VIEWER_TYPES",
    "ensure_utf8_streams",
    "viewer_cfg",
    "viewer_url",
]

VIEWER_TYPES: tuple[str, ...] = ("newton", "rerun", "viser")
"""Backends the seam can name, in the order this module prefers them for *watching* a run [-].

``viser`` first for a browser-attached session, ``rerun`` second for a recorded one, and ``newton`` opens its own
window. Upstream also ships a ``kit`` backend; it is not here, because it needs an Isaac Sim app that this stack
neither installs nor declares (``docs/01-dependencies`` section 2).
"""

FRAMING: dict[str, tuple[float, float, float]] = {
    "eye": (1.5, -1.1, 0.85),
    "lookat": (0.5, 0.0, 0.05),
}
"""Where to put the camera for **this** task [m, world], as ``(x, y, z)``.

The shared :class:`VisualizerCfg` defaults are ``eye=(4, -4, 3)`` and ``lookat=(0, 0, 0)`` — the world origin, which for
this scene is the robot's **base**. The action is on the table at ``x = 0.5``, where the cups are, so a default-framed
view watches the robot's hip from four metres away and the grasp happens in a corner of the frame. These values look at
the middle of the table from 1.7 m away and 28 degrees above it, which fills the frame with the hand and the cup.
"""

_SETTINGS: dict[str, Any] = {
    "newton": NewtonVisualizerCfg,
    "rerun": RerunVisualizerCfg,
    "viser": ViserVisualizerCfg,
}


def ensure_utf8_streams() -> None:
    """Reconfigures ``stdout``/``stderr`` to UTF-8 so a visualizer's startup banner cannot kill a run.

    **Measured, and it is not cosmetic.** On this box the console encoding is **GBK**, and the rerun visualizer prints a
    box-drawing banner from its startup path (``BaseVisualizer.flush_startup_messages``). ``print`` then raises
    ``UnicodeEncodeError: 'gbk' codec can't encode character '\\u2577'`` — and that raise happens *inside*
    ``sim.render()`` → ``update_visualizers()``, i.e. from inside ``env.step``. A banner about how to open a viewer
    takes the entire run down with it.

    Setting ``PYTHONIOENCODING=utf-8`` would also work, but only if every caller remembers to; reconfiguring here makes
    the fix a property of selecting a viewer. ``errors="replace"`` is deliberate: a startup message is worth less than
    the run, so an unmappable character should degrade to ``?`` rather than propagate.
    """
    for stream in (sys.stdout, sys.stderr):
        _reconfigure_stream(stream)


def _reconfigure_stream(stream: Any) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if not callable(reconfigure):
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except (ValueError, OSError):
        return


def viewer_cfg(
    name: str,
    *,
    visible_envs: int = 1,
    record_to_rrd: str | None = None,
    port: int | None = None,
    open_browser: bool = False,
    **overrides: Any,
) -> Any:
    """Returns a visualizer config for a named backend, framed on this task's workspace.

    Args:
        name: One of :data:`VIEWER_TYPES`.
        visible_envs: How many environments to draw [-]. ``1`` by default and that matters: a vectorised scene can hold
            thousands, and a backend left to draw all of them is both unusably slow and unreadable. The **first**
            environment is drawn, not a random one — a view that jumps between environments every frame cannot be used
            to watch a demonstration.
        record_to_rrd: File to record to, for ``rerun`` [path]. ``None`` leaves it unset.
        port: Override the backend's serving port [-]. ``viser`` defaults to 8080 and ``rerun`` to a web port of 9090
            with a gRPC port of 9876.
        open_browser: Let the backend open a browser tab itself [-]. Off by default, because the address is printed
            instead and a background run should not seize a browser.
        **overrides: Any other field of the backend's config, set verbatim.

    Returns:
        The backend's config, ready for ``cfg.sim.visualizer_cfgs``.

    Raises:
        ValueError: If ``name`` is not a known backend.
    """
    _validate_viewer(name)
    ensure_utf8_streams()
    settings = _viewer_settings(
        name,
        visible_envs,
        record_to_rrd,
        port,
        open_browser,
    )
    settings.update(overrides)
    return _SETTINGS[name](**settings)


def _validate_viewer(name: str) -> None:
    if name not in _SETTINGS:
        raise ValueError(
            f"unknown visualizer {name!r}; expected one of "
            f"{', '.join(VIEWER_TYPES)}"
        )


def _viewer_settings(
    name: str,
    visible_envs: int,
    record_to_rrd: str | None,
    port: int | None,
    open_browser: bool,
) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "eye": FRAMING["eye"],
        "lookat": FRAMING["lookat"],
        "max_visible_envs": int(visible_envs),
        "visible_env_indices": list(range(int(visible_envs))),
        "randomly_sample_visible_envs": False,
    }
    _apply_browser_settings(settings, name, open_browser)
    _apply_network_settings(
        settings,
        name,
        record_to_rrd,
        port,
    )
    return settings


def _apply_browser_settings(
    settings: dict[str, Any],
    name: str,
    open_browser: bool,
) -> None:
    if name not in ("rerun", "viser"):
        return
    settings["open_browser"] = bool(open_browser)


def _apply_network_settings(
    settings: dict[str, Any],
    name: str,
    record_to_rrd: str | None,
    port: int | None,
) -> None:
    if name == "rerun":
        _apply_rerun_settings(settings, record_to_rrd, port)
    if name == "viser" and port is not None:
        settings["port"] = int(port)


def _apply_rerun_settings(
    settings: dict[str, Any],
    record_to_rrd: str | None,
    port: int | None,
) -> None:
    if record_to_rrd is not None:
        settings["record_to_rrd"] = str(record_to_rrd)
    if port is not None:
        settings["web_port"] = int(port)


def viewer_url(name: str, config: Any) -> str | None:
    """Returns the address to open to watch a run, or ``None`` for a backend that has no browser view.

    Printed rather than opened, because a run is often started in the background and the address is the thing a person
    actually needs. This is also the check that a viewer tier did *something*: a backend that failed to import is logged
    and skipped upstream, so a run can complete with no viewer at all and nothing in its exit code to say so.

    Args:
        name: The backend name.
        config: The config returned by :func:`viewer_cfg`.

    Returns:
        An ``http://`` URL, or ``None`` if the backend has no web view.
    """
    if name == "viser":
        return f"http://localhost:{int(config.port)}"
    if name == "rerun":
        return f"http://localhost:{int(config.web_port)}"
    return None
