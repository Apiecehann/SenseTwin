"""The entries a run carries: one statement per camera, the order they resolve in, and what is refused.

A task config's ``sensors:`` block is a sequence or a mapping of camera statements, and :func:`camera_mounts` is what
turns them into the panel list a run draws and records. This is the container rather than the mount: an entry named
twice, a name that cannot be one, a resolution stated as one number, and the order the caller's own list is kept in.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from hardware.sensors.camera import (
    camera_mounts,
    per_view,
)
from hardware.sensors.kinds import SensorCfg

from _camera_scene import (
    _CFG,
    SCENE_CAMERA,
    SCENE_ENTRY,
    SHIPPED,
    WRIST_CAMERA,
    WRIST_ENTRY,
)


#: A camera no sheet states, as a plain mapping — the shape a command line or a probe holds. Every field of its mount is
#: stated, because an entry inherits nothing: it stands over the table looking down at it.
TABLE_TOP = {
    "name": "tabletop",
    "kind": "camera",
    "bind": "Table",
    "eye": (0.5, 0.0, 1.2),
    "lookat": (0.5, 0.0, 0.0),
    "up": (1.0, 0.0, 0.0),
    "projection": "perspective",
    "fov_deg": 60.0,
    "width": 320,
    "height": 180,
}


def test_a_camera_entry_reads_a_sensor_cfg_and_a_mapping_the_same_way():
    """The tier does not import ``tasks``; a config's entry and a plain mapping are the same statement.

    One is what the sheet and a task config carry, the other is what a command line or a probe has. The duck typing is
    what keeps the dependency direction (``hardware`` knows nothing about ``tasks``) without a second vocabulary — and
    the entry names itself, so a sequence of entries needs no keys beside it.
    """
    entry = SensorCfg(**TABLE_TOP)
    assert camera_mounts((entry,)) == camera_mounts((TABLE_TOP,)), "one statement, two containers"

    assert per_view((entry,)) == {"tabletop": entry}, "a sequence of entries names its own sensors"
    assert per_view({"wrist": entry}) == {"wrist": entry}, "a mapping is already keyed by name"
    assert per_view(None) == {}, "and a run that states none holds none"


def test_a_camera_entry_that_cannot_be_one_is_refused_rather_than_guessed_at():
    """Three ways a camera statement can disagree with itself, each refused by name.

    A mapping's key and the entry's own ``name`` are two statements of one thing — a file can set the second — and a
    resolution stated as one number is a grid that cannot be built. Neither is recoverable, and both would otherwise
    show up as a camera that quietly is not the one the run stated.
    """
    with pytest.raises(ValueError, match="keyed by the camera it is about"):
        camera_mounts({"wrist": {**TABLE_TOP, "name": "scene"}})
    with pytest.raises(ValueError, match="a resolution"):
        camera_mounts((replace(WRIST_ENTRY, height=None),))
    with pytest.raises(ValueError, match="whole number of pixels"):
        camera_mounts((replace(WRIST_ENTRY, width=240.5),))
    # The lens' own rules are still the only rules: a plane distortion on a panorama is the lens' refusal, not a list's.
    with pytest.raises(ValueError, match="image plane"):
        camera_mounts((replace(WRIST_ENTRY, projection="panoramic", radial=(-0.28, 0.07)),))


def test_the_entries_resolve_in_the_order_given_and_a_name_stated_twice_is_refused():
    """Wrist-only, scene-only and both are one list of entries, resolved here and validated here.

    This is the whole of the data-generation choice: a task config's ``sensors:`` block lists the cameras, and
    everything downstream asks :func:`camera_mounts` what those entries are. So the three settings of the study are
    enumerated below, and both failure modes — one camera stated twice, and an entry whose name cannot be one — are
    refusals rather than a quietly shorter panel list.
    """
    assert _CFG.sensors.views == ("wrist", "scene"), "the sheet's order, and the order a recording draws"
    assert tuple(mount.name for mount in SHIPPED) == ("wrist", "scene"), "and the order the mounts come back in"
    assert camera_mounts((WRIST_ENTRY,)) == (WRIST_CAMERA,), "wrist-only"
    assert camera_mounts((SCENE_ENTRY,)) == (SCENE_CAMERA,), "scene-only"
    assert camera_mounts((WRIST_ENTRY, SCENE_ENTRY)) == (WRIST_CAMERA, SCENE_CAMERA), "both"
    assert camera_mounts(()) == (), "no camera at all is a state-only task, not an error"

    # The order is the caller's: the panel on the left is the first entry, which is how the shipped two-panel video
    # has always been laid out.
    assert camera_mounts((SCENE_ENTRY, WRIST_ENTRY)) == (SCENE_CAMERA, WRIST_CAMERA)

    # One camera is one entry, so a second statement of one name is a camera that would be drawn twice under it; and a
    # name that cannot be one is refused where it first becomes one, before anything is resolved from it.
    with pytest.raises(ValueError, match="stated twice"):
        camera_mounts((WRIST_ENTRY, WRIST_ENTRY))
    with pytest.raises(ValueError, match="is not a camera name"):
        camera_mounts(({**TABLE_TOP, "name": "head cam"},))
