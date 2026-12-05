"""Compatibility bridge for IsaacLab runtime APIs retired after v3.0.0.

The vendored IsaacLab sources remain read-only. SenseTwin still has call sites
written against two render-context conveniences that v3 removed:

* ``RenderContext.get_renderer()``
* ``RenderContext.reset_transform_cadence()``

The first is restored as a lookup over the registry v3 already keeps. The
second becomes a no-op because v3 refreshes renderer transforms from the scene
data producer versions on every render.

The same bridge keeps local asset resolution kitless. IsaacLab v3 asks
``omni.client`` for a remote fingerprint even after resolving a missing local
reference, such as an MDL module. A local missing path is simply absent, so it
must not pull Kit into the process.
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


def _reset_transform_cadence(_context: Any) -> None:
    """Accept the retired cadence reset; v3 refreshes transforms per render."""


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


def _restore_render_context(names: list[str]) -> None:
    """Restore removed render-context methods when the carrier lacks them."""
    from isaaclab.renderers.render_context import RenderContext

    methods = {
        "get_renderer": _get_renderer,
        "reset_transform_cadence": _reset_transform_cadence,
    }
    for name, method in methods.items():
        if hasattr(RenderContext, name):
            continue
        setattr(RenderContext, name, method)
        names.append(f"RenderContext.{name}")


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
    _restore_render_context(applied)
    _restore_asset_checks(applied)
    _APPLIED = tuple(applied)
    return _APPLIED
