"""Compatibility bridge for IsaacLab runtime APIs SenseTwin still needs.

The vendored IsaacLab sources remain read-only, and two of their gaps are
answered here:

* ``RenderContext.get_renderer()``: v3 keeps the registered renderers in
  ``_renderer_entries`` and exposes registration, validation and rendering,
  but no public lookup from a ``RendererCfg`` to the renderer object. A run
  that rebuilds a camera on its renderer's current USD stage needs that
  lookup to find the renderer it is rebuilding, so it is restored over the
  registry v3 already keeps.
* ``assets.check_file_path``: v3 asks ``omni.client`` for a remote fingerprint
  even after resolving a missing local reference, such as an MDL module. A
  local missing path is simply absent, so it must not pull Kit into the
  process.
"""

from __future__ import annotations

import os
from typing import Any, Callable
from urllib.parse import urlparse

__all__ = ["apply"]

_APPLIED: tuple[str, ...] | None = None


def _get_renderer(context: Any, cfg: Any) -> Any:
    """Return the registered renderer selected by a renderer config."""
    for stored_cfg, renderer in context._renderer_entries:
        if stored_cfg is cfg or stored_cfg == cfg:
            return renderer
    raise KeyError(f"renderer config is not registered: {cfg!r}")


def _is_remote_path(path: str) -> bool:
    """Return whether a path is remote rather than a local absolute path."""
    return len(urlparse(path).scheme) > 1 and not os.path.isabs(path)


def _local_asset_check(original: Callable[[str], int]) -> Callable[[str], int]:
    """Answer missing local files without asking ``omni.client``."""

    def check_file_path(path: str) -> int:
        if _is_remote_path(path):
            return original(path)
        return 1 if os.path.isfile(path) else 0

    check_file_path._sensetwin_local_only = True  # type: ignore[attr-defined]
    return check_file_path


def _restore_renderer_lookup(names: list[str]) -> None:
    """Provide the renderer lookup when the carrier exposes only its private table."""
    from isaaclab.renderers.render_context import RenderContext

    if hasattr(RenderContext, "get_renderer"):
        return
    RenderContext.get_renderer = _get_renderer
    names.append("RenderContext.get_renderer")


def _restore_asset_checks(names: list[str]) -> None:
    """Prevent a local missing dependency from entering the remote stat path."""
    from isaaclab.utils import assets

    if getattr(assets.check_file_path, "_sensetwin_local_only", False):
        return
    assets.check_file_path = _local_asset_check(assets.check_file_path)
    names.append("assets.check_file_path")


def apply() -> tuple[str, ...]:
    """Apply the IsaacLab runtime bridge once and report what is in effect."""
    global _APPLIED
    if _APPLIED is not None:
        return _APPLIED
    applied: list[str] = []
    _restore_renderer_lookup(applied)
    _restore_asset_checks(applied)
    _APPLIED = tuple(applied)
    return _APPLIED
