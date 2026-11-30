"""The sky: the one background statement, and the ball a camera's renderer draws it as.

The third subject of the statement and tested apart from the rig, the paint and the map because it is not a row: a ball
is added to the scene and levelled from the light arrays that renderer holds (`docs/02-tasks` §10.4)."""

from __future__ import annotations

import pytest

from tasks.appearance import AppearanceCfg, SkyCfg

from _appearance_scene import _refused


# --------------------------------------------------------------------------- the sky


def test_a_sky_is_a_statement_and_no_sky_is_not() -> None:
    """A ball is a background the frame did not have, so stating one states something — with or without a map on it."""
    assert AppearanceCfg(sky=SkyCfg()).stated()
    assert not AppearanceCfg().stated()
    assert AppearanceCfg().sky is None


def test_the_shipped_sky_is_a_flat_ball_far_away() -> None:
    """What the defaults are, because each of them is a visible decision: no map, fifty metres, thirty-two bands."""
    sky = SkyCfg()
    assert sky.image is None, "no map is a flat sky, which is a background and not an absence"
    assert sky.radius == 50.0
    assert sky.segments == 32


@pytest.mark.parametrize(
    ("sky", "fragment"),
    (
        (SkyCfg(radius=0.0), "radius is a distance"),
        (SkyCfg(radius=-1.0), "radius is a distance"),
        (SkyCfg(segments=3), "segments is a count"),
        (SkyCfg(image="no/such/envmap.jpg"), "not a file this machine can read"),
    ),
)
def test_a_sky_outside_its_domain_is_refused(sky: SkyCfg, fragment: str) -> None:
    """A ball of no size, a ball of three bands and a map that is not there are all refused while the config is built."""
    _refused(AppearanceCfg(sky=sky), fragment)


def test_the_sky_image_check_is_a_path_check(tmp_path) -> None:
    """What is checked is that the path names a file, not that the file decodes.

    Decoding it here would mean loading an image while a *config* is built, which this module does not do (and could not:
    the loader is the stack's, and only ``deps`` imports the stack). A file that is not an image is caught by the
    renderer when it builds its texture table, which names the path it could not load.
    """
    image = tmp_path / "equirect.png"
    image.write_bytes(b"a file, which is all this check is about")
    AppearanceCfg(sky=SkyCfg(image=str(image))).verify()


def test_the_manifest_states_the_sky() -> None:
    """A collection drawn against an environment is not the same dataset as one drawn against a void."""
    from tasks.spec import stated_appearance

    assert stated_appearance(AppearanceCfg())["sky"] is None
    stated = stated_appearance(AppearanceCfg(sky=SkyCfg(image="room.jpg", radius=40.0, segments=16)))["sky"]
    assert stated == {"image": "room.jpg", "radius": 40.0, "segments": 16}


# ------------------------------------------------------------------ refusals


def test_a_sky_with_no_camera_view_is_refused() -> None:
    """The sky is drawn by a camera's renderer and levelled from the light arrays that renderer holds.

    A task with no camera builds no renderer, so a ball would be added to the scene and never drawn, and nothing would be
    there to read its level from: the whole statement would be one that never lands. The tier carries no camera, so this
    is the *empty* sensor block — which is what a bare play config is, and what a sheet that declares no camera states.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupPlayCfg

    with pytest.raises(ValueError, match="declares no camera"):
        MoveCupPlayCfg(sensors=SensorsCfg(entries=()), appearance=AppearanceCfg(sky=SkyCfg()))
