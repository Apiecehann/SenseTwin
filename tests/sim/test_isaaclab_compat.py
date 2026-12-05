"""IsaacLab v3 compatibility restored by the simulation seam."""

from __future__ import annotations

import sys
from types import SimpleNamespace


def test_renderer_lookup_is_restored_once() -> None:
    from isaaclab.renderers.render_context import RenderContext
    from sensetwin.sim import isaaclab_compat

    first = isaaclab_compat.apply()
    second = isaaclab_compat.apply()

    assert first == second
    assert hasattr(RenderContext, "get_renderer")
    assert hasattr(RenderContext, "reset_transform_cadence") is False


def test_restored_renderer_lookup_uses_v3_registry() -> None:
    from sensetwin.sim import isaaclab_compat

    cfg = object()
    renderer = object()
    context = SimpleNamespace(_renderer_entries=((cfg, renderer),))

    assert isaaclab_compat._get_renderer(context, cfg) is renderer


def test_missing_local_mdl_does_not_import_omni(monkeypatch) -> None:
    from isaaclab.utils import assets
    from sensetwin.sim import isaaclab_compat

    monkeypatch.setitem(sys.modules, "omni", None)
    assert isaaclab_compat.apply()

    assert assets.check_file_path(r"C:\missing\OmniPBR.mdl") == 0
