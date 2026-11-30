"""The lens a run states: a run-wide projection or field of view, a per-entry one, and which of them wins.

`hardware.sensors.camera.camera_mounts` is where a camera's lens is decided, and the two scopes it takes are the *same*
resolution, so a per-entry field and a run-wide one cannot mean different things. What is pinned here is the precedence
field by field, that a projection keeps the framing an entry measured while a field of view re-solves it, and that a
re-lens reaches both the prim's intrinsics and the lens a recording states
(`tests/hardware/test_camera_tier.py` pins what the mounts' own lenses *are*).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from hardware.sensors import rays
from hardware.sensors.camera import camera_mounts

from _camera_scene import (
    SCENE_CAMERA,
    SCENE_ENTRY,
    SHIPPED,
    WRIST_CAMERA,
    WRIST_ENTRY,
)


def test_a_run_can_re_lens_the_cameras_it_carries_and_the_sheets_own_lenses_are_the_default():
    """The two overrides, with the tools' meanings: a projection keeps the framing, a field of view re-solves it.

    A projection on its own is the *same view through a different map* — the field of view is what frames the shot, and
    a fisheye spends its pixels by the angle where a pinhole spends them by ``tan``, so the focal length in pixels does
    move while the angle does not. A field of view is the angle stated directly, with the focal length solved for it so
    the two cannot disagree. Neither touches an entry that states its own lens: the sheet states both cameras whole, and
    the run-wide statement is what a caller names for a camera whose entry leaves the field out
    (:func:`hardware.sensors.camera.camera_mounts`).
    """
    assert camera_mounts((WRIST_ENTRY,)) == (WRIST_CAMERA,), "no override is the entry's own mount, to the object"
    assert camera_mounts((WRIST_ENTRY,), projection="fisheye_equidistant") == (WRIST_CAMERA,), (
        "the sheet's entry states its own projection, so a run-wide one cannot silently re-draw it"
    )
    # What a run-wide statement is *for*: the entries that leave the field out fall back to it, field by field.
    no_projection = (
        replace(WRIST_ENTRY, projection=None),
        replace(SCENE_ENTRY, projection=None),
    )

    same_framing = camera_mounts(no_projection, projection="fisheye_equidistant")
    for mount, shipped in zip(same_framing, SHIPPED):
        assert mount.lens.mode == "fisheye_equidistant"
        assert mount.lens.horizontal_fov_deg == pytest.approx(shipped.lens.horizontal_fov_deg), (
            "a projection is not a re-frame: the angle that frames the shot is the entry's"
        )
        assert mount.position == shipped.position and mount.forward == shipped.forward, "and not a move"
        assert mount.name == shipped.name

    reframed = camera_mounts((replace(WRIST_ENTRY, fov_deg=None),), fov_deg=120.0)[0].lens
    assert reframed.mode == "perspective", "a field of view alone keeps the entry's own projection"
    assert reframed.horizontal_fov_deg == pytest.approx(120.0)
    assert reframed.width == WRIST_CAMERA.width and reframed.height == WRIST_CAMERA.height

    both = camera_mounts((replace(WRIST_ENTRY, projection=None, fov_deg=None),), projection="fisheye_equidistant", fov_deg=200.0)[0].lens
    assert both.mode == "fisheye_equidistant"
    assert both.horizontal_fov_deg == pytest.approx(200.0)
    assert rays.limitation(both) == "", "a 200-degree fisheye still covers its whole frame: f=137 px at a 275 px corner"

    # The lens' own rules are the only rules, so an impossible request is refused by the lens and not by a list here.
    with pytest.raises(ValueError, match="orthographic"):
        camera_mounts((replace(WRIST_ENTRY, projection=None),), fov_deg=90.0, projection="orthographic")
    with pytest.raises(ValueError, match="not one of"):
        camera_mounts((replace(WRIST_ENTRY, projection=None),), projection="spherical")


def test_a_re_lensed_view_reaches_the_camera_config_and_the_recording() -> None:
    """The override is only real if it changes the prim *and* the lens the recording states, both from one resolution."""
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupPlayCfg

    entry = replace(WRIST_ENTRY, projection=None, fov_deg=None)
    cfg = MoveCupPlayCfg(sensors=SensorsCfg(entries=(entry,), projection="fisheye_equidistant", fov_deg=200.0))
    assert cfg.scene.camera_wrist is not None
    lens = cfg.sensors.resolved_mounts()[0].lens
    assert lens.mode == "fisheye_equidistant"
    assert lens.horizontal_fov_deg == pytest.approx(200.0)
    assert cfg.scene.camera_wrist.spawn.focal_length == pytest.approx(lens.focal_length)
    assert cfg.scene.camera_wrist.spawn.horizontal_aperture == pytest.approx(lens.horizontal_aperture)


def test_one_entry_states_its_own_lens_beside_the_run_wide_one():
    """The per-entry lens, and the precedence: this entry's field wins, the run-wide one is the default for the rest.

    The case the run-wide flags cannot express is the reason this exists — a 200-degree wrist fisheye beside a 58-degree
    scene pinhole is two cameras, not one run with a preference — and the two scopes are the *same* resolution
    (:func:`hardware.sensors.camera.camera_mounts`), so a per-entry field and a run-wide one cannot mean different
    things. Every field is checked, because "the per-entry statement wins" is only true field by field.
    """
    open_scene = replace(SCENE_ENTRY, projection=None, fov_deg=None)
    mixed = camera_mounts(
        (replace(WRIST_ENTRY, projection="fisheye_equidistant", fov_deg=200.0), open_scene),
        projection="fisheye_equisolid",
        fov_deg=120.0,
    )
    assert mixed[0].lens.mode == "fisheye_equidistant"
    assert mixed[0].lens.horizontal_fov_deg == pytest.approx(200.0)
    assert mixed[0].lens.focal_px != pytest.approx(WRIST_CAMERA.lens.focal_px), "a re-frame moves the focal length"
    assert mixed[1].lens.mode == "fisheye_equisolid", "an entry that states no lens takes the run-wide one"
    assert mixed[1].lens.horizontal_fov_deg == pytest.approx(120.0)
    assert rays.limitation(mixed[0].lens) == "", "a per-entry fisheye covers the frame it is drawn on"

    # The run-wide statement is what an entry that states nothing falls back to, field by field rather than as a block.
    both = camera_mounts(
        (replace(WRIST_ENTRY, projection="fisheye_equidistant", fov_deg=None), open_scene),
        projection="fisheye_equisolid",
        fov_deg=120.0,
    )
    assert both[0].lens.mode == "fisheye_equidistant", "this entry's projection beats the run-wide one"
    assert both[0].lens.horizontal_fov_deg == pytest.approx(120.0), "... and the run-wide angle still applies to it"
    assert both[1].lens.mode == "fisheye_equisolid"
    assert both[1].lens.horizontal_fov_deg == pytest.approx(120.0)

    # The resolution is a field like any other, and a lens at another resolution is a new lens with the same view: the
    # focal length in pixels scales with the width, so the field of view does not move.
    resized = camera_mounts((replace(SCENE_ENTRY, width=240, height=135),))[0].lens
    assert (resized.width, resized.height) == (240, 135)
    assert resized.horizontal_fov_deg == pytest.approx(SCENE_CAMERA.lens.horizontal_fov_deg)

    # A calibration is stated per entry, because that is what a calibration is: of one camera.
    barrel = camera_mounts((replace(WRIST_ENTRY, radial=(-0.28, 0.07)),))[0].lens
    assert not barrel.is_ideal and barrel.distortion.radial == (-0.28, 0.07, 0.0)
    assert WRIST_CAMERA.lens.is_ideal, "and the sheet's own mount is untouched by it"

    # And the widest angle a lens is modelled for, which is how a 200-degree fisheye says 200 rather than a half turn.
    limited = camera_mounts((replace(WRIST_ENTRY, projection="fisheye_equidistant", angular_limit_deg=100.0),))[0].lens
    assert limited.domain_deg == pytest.approx(100.0)
    unstated = camera_mounts((replace(WRIST_ENTRY, projection="fisheye_equidistant"),))[0].lens
    assert unstated.domain_deg == pytest.approx(180.0), "the mode's own domain, which is a half turn"
    assert unstated.angular_limit_deg is None and limited.angular_limit_deg == pytest.approx(100.0)
