"""Where a Panda gel pad sits on its jaw, and what that placement does to the grasp's width.

The mount is a measured pose, and it is the one thing a tactile run cannot get wrong quietly: a pad that stands
across its jaw instead of on it still lets the rigid finger carry the object, so the task succeeds while every
number the sensor exists to produce reads zero. These tests read the placement back out as axes and as the face the
closed width presses.
"""

from __future__ import annotations

import numpy as np

from sensetwin.envs.kit_geometry import (
    GRASP_INTERFERENCE_SOLID,
    cube_contact_radius,
    cube_grasp_width,
    pad_standoff,
)
from sensetwin.sensors.presets.calibration import PAD_ASSET_BY_XENSE
from sensetwin.sensors.presets.tactile import pad_mount
from sensetwin.sensors.tactile.gel import PadSpec
from sensetwin.sensors.tactile.pad_io import read_pad

CUBE = (0.025, 0.025, 0.025)


def _spec(is_left: bool) -> PadSpec:
    pos, rot = pad_mount("panda", False, is_left)
    return PadSpec(
        name="pad_left" if is_left else "pad_right",
        pad=PAD_ASSET_BY_XENSE[False],
        bind="panda_leftfinger" if is_left else "panda_rightfinger",
        pos=pos,
        rot=rot,
    )


def _in_link(spec: PadSpec, vertices: np.ndarray) -> np.ndarray:
    frame = spec.frame
    return np.asarray(vertices, dtype=np.float64) @ frame[:3, :3].T + frame[:3, 3]


def test_the_panda_pad_faces_the_other_jaw_from_the_jaws_own_face() -> None:
    # The jaw's grip face is the plane y = 0 in the link frame and the jaws close along y, so a pad on that face has
    # its contact face on y = -thickness and its body running from there to y = 0 - into the jaw and no further.
    rig = read_pad(PAD_ASSET_BY_XENSE[False])
    thickness = float(rig.mesh.thickness)
    for is_left in (True, False):
        spec = _spec(is_left)
        body = _in_link(spec, rig.mesh.vertices)
        coat = _in_link(spec, rig.coat_surface(np.asarray(rig.mesh.vertices, np.float32))[0])
        assert abs(float(np.ptp(coat[:, 1]))) < 1e-6, f"pad on {'left' if is_left else 'right'} is not a plane in y"
        assert abs(float(coat[:, 1].min()) + thickness) < 1e-6, "the contact face is not the pad's thickness in"
        assert float(body[:, 1].max()) < 1e-6, "the pad's body reaches past the jaw's face, into the grasp"
        # the face itself: 20 mm across the jaw, 24 mm down the finger, which is the asset's own 24 x 20
        assert abs(float(np.ptp(coat[:, 0])) - 0.020) < 1e-6
        assert abs(float(np.ptp(coat[:, 2])) - 0.024) < 1e-6


def test_the_gels_contact_face_is_what_the_closed_width_places_on_the_object() -> None:
    # `pad_standoff` is the gel's own standoff, so removing it from the closed width must leave exactly the width a
    # bare jaw would close to - the press is measured at the gel, and the jaw's collider stays behind it.
    specs = [_spec(True), _spec(False)]
    standoff = pad_standoff(specs)
    thickness = float(read_pad(PAD_ASSET_BY_XENSE[False]).mesh.thickness)
    assert abs(standoff - thickness) < 1e-6
    closed = cube_grasp_width(CUBE, jaw_standoff=standoff)
    bare = cube_grasp_width(CUBE)
    assert abs((closed - standoff) - bare) < 1e-12
    assert abs(bare - (cube_contact_radius(CUBE) - GRASP_INTERFERENCE_SOLID)) < 1e-12
