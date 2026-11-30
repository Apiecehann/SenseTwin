"""The viewer tier: which backends can be selected, and what a selection actually changes.

No simulator here. What these pin is the part of a run's visibility that is a *config* decision and therefore easy to
get silently wrong: `is_rendering` is read once per step and decides whether `sim.render()` is called at all
(`docs/07-visualization` §4), so a viewer that is configured but not *selected* draws nothing while the run still
exits 0. The framing and the environment selection are pinned here for the same reason — both default to something
unusable for this scene.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from visualization import FRAMING, VIEWER_TYPES, ensure_utf8_streams, viewer_cfg, viewer_url

VIEWER_SOURCE = Path(__file__).resolve().parents[2] / "visualization" / "viewer.py"


def test_every_backend_the_seam_can_name_is_offered():
    """The ladder's three backends, and all three are served by this process rather than by an app.

    Upstream ships a fourth, ``kit``, which needs an Isaac Sim app. It is not a backend here, and the count is asserted
    so that re-adding one is a decision rather than a side effect (``docs/01-dependencies`` section 2).
    """
    assert set(VIEWER_TYPES) == {"newton", "rerun", "viser"}
    assert len(VIEWER_TYPES) == 3


def test_an_unknown_backend_is_rejected_by_name():
    with pytest.raises(ValueError, match="unknown visualizer"):
        viewer_cfg("nvtop")


def test_the_framing_looks_at_this_tasks_workspace_not_the_world_origin():
    """The shared default is `eye=(4,-4,3)`, `lookat=(0,0,0)` — this task's robot *base*.

    The cups are on a table at x = 0.5 m, so a default-framed view puts the action in a corner of the frame. A viewer
    whose camera is wrong is a viewer nobody uses, which is why this is asserted rather than left to taste.
    """
    assert FRAMING["lookat"] != (0.0, 0.0, 0.0), "the lookat must not be the world origin for this task"
    assert 0.3 < FRAMING["lookat"][0] < 0.8, "the lookat should sit over the table the cups stand on"
    eye, lookat = FRAMING["eye"], FRAMING["lookat"]
    distance = sum((a - b) ** 2 for a, b in zip(eye, lookat, strict=True)) ** 0.5
    assert 1.0 < distance < 3.0, f"a {distance:.1f} m viewing distance is too far or too close to watch a grasp"
    assert eye[2] > lookat[2], "the camera should look down at the table rather than along it"

    for name in ("viser", "rerun", "newton"):
        cfg = viewer_cfg(name)
        assert (cfg.eye, cfg.lookat) == (FRAMING["eye"], FRAMING["lookat"]), f"{name} ignores the framing"


def test_one_environment_is_drawn_and_it_is_the_same_one_every_frame():
    """A vectorised scene draws thousands of robots; a randomly sampled one jumps between them.

    Neither is watchable, and both are defaults: `max_visible_envs=None` draws everything and
    `randomly_sample_visible_envs=True` re-picks each frame. A demonstration needs the environment the controller is being
    judged in, held still.
    """
    for name in ("viser", "rerun", "newton"):
        cfg = viewer_cfg(name)
        assert cfg.max_visible_envs == 1
        assert cfg.visible_env_indices == [0]
        assert cfg.randomly_sample_visible_envs is False

    wider = viewer_cfg("viser", visible_envs=4)
    assert wider.max_visible_envs == 4 and wider.visible_env_indices == [0, 1, 2, 3]


def test_the_browser_address_is_reported_for_the_backends_that_have_one():
    """The address is the deliverable for a background run, and it is also the proof a viewer was selected at all."""
    assert viewer_url("viser", viewer_cfg("viser")) == "http://localhost:8080"
    assert viewer_url("viser", viewer_cfg("viser", port=8090)) == "http://localhost:8090"
    assert viewer_url("rerun", viewer_cfg("rerun")) == "http://localhost:9090"
    assert viewer_url("newton", viewer_cfg("newton")) is None, "a native window has no address to print"


def test_rerun_can_record_to_a_file_as_well_as_serve():
    """Recording is what makes a viewed run reviewable after the fact, which is the tier's acceptance criterion."""
    cfg = viewer_cfg("rerun", record_to_rrd="/tmp/x.rrd")
    assert cfg.record_to_rrd == "/tmp/x.rrd"
    assert viewer_cfg("rerun").record_to_rrd is None


def test_the_console_is_switched_to_utf8_before_a_viewer_can_print():
    """The GBK crash, pinned.

    Measured on this box: the rerun visualizer prints a box-drawing startup banner, and with a GBK console that raises
    ``UnicodeEncodeError`` from *inside* ``sim.render()`` — so a banner about how to open a viewer takes the run down.
    Reconfiguring the stream is what stops a cosmetic message from being fatal.
    """
    ensure_utf8_streams()
    encoding = (getattr(sys.stdout, "encoding", "") or "").lower()
    assert encoding.replace("-", "") == "utf8", f"stdout is still {encoding!r}; a banner with box-drawing would crash"


def test_the_viewer_reaches_the_stack_only_through_the_seam():
    """The dependency-direction rule, enforced on this module rather than documented for it.

    `visualization` is a peer of `hardware` and `tasks`, so the same rule applies: the third-party stack is reachable
    only from `deps`.
    """
    roots = {
        (node.module or "").split(".")[0]
        for node in ast.walk(ast.parse(VIEWER_SOURCE.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(VIEWER_SOURCE.read_text(encoding="utf-8")))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    for forbidden in ("isaaclab", "isaaclab_visualizers", "newton", "warp", "omni", "torch"):
        assert forbidden not in roots, f"{forbidden} is imported in {VIEWER_SOURCE.name}; it must go through deps"
    assert "deps" in roots, "the viewer is expected to reach the backends through the deps seam"
