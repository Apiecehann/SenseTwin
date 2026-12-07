"""The cube-in-plate family's contact model, pinned where the defect was."""

from __future__ import annotations

from sensetwin.envs.cube_plate.assets import CONTACT_DIMENSION_BODIES, HYDROELASTIC_BODIES, OBJECT_NAMES
from sensetwin.envs.kit import TABLE_BODY
from sensetwin.sensors.tactile.contact import FINGER_BODIES


def test_both_pads_and_both_objects_take_hydroelastic_contact() -> None:
    for name in (*FINGER_BODIES, *OBJECT_NAMES):
        assert name in HYDROELASTIC_BODIES, name


def test_the_table_takes_hydroelastic_contact_so_the_plate_has_a_support() -> None:
    # A point contact cannot carry the plate: its cylinder's narrow phase against the table's box returns one point,
    # measured at 0.00 N under a 0.22 kg disc, and the disc then leaves the table untouched and falls through it.
    assert TABLE_BODY in HYDROELASTIC_BODIES


def test_contact_dimension_still_covers_both_objects() -> None:
    assert tuple(CONTACT_DIMENSION_BODIES) == OBJECT_NAMES


def test_the_grasp_centres_the_pads_on_the_cube() -> None:
    # Centre-to-centre: the tool stands one pad-face midpoint above the object's origin, which is the same constant the
    # die and the bar take. The kit's face-above-the-mass rule would put a 30 mm cube's pads 2.5 mm into the table.
    from sensetwin.envs.cube_plate.cfg import CubePlateCfg
    from sensetwin.robots.franka import FRANKA_PAD_FACE_MID

    assert CubePlateCfg().grasp_z_offset == FRANKA_PAD_FACE_MID


def test_the_cube_is_sized_by_the_grasp_and_the_table_and_not_by_the_sensor() -> None:
    # The bounds are the hand's and the gel's: the cube has to be wider than the gel's face so the press lands on a
    # face, taller than it so the gel cannot wrap the object's top and bottom edges, small enough to enter the 80 mm
    # opening with 8 mm of pads inside it, and tall enough that the gel's lower edge stays off the table at the grasp.
    # A pad's *picture* bounds nothing: it is narrower than the gel itself, so an object bigger than the sensor is the
    # ordinary case rather than a defect.
    import numpy as np

    from sensetwin.envs.cube_plate.assets import CUBE_HALF_HEIGHT, CUBE_SIDE
    from sensetwin.robots.franka import FRANKA_GRIPPER_OPEN_Q, FRANKA_PAD_FACE_MID
    from sensetwin.sensors.presets.calibration import PAD_ASSET_BY_XENSE, PAD_FACE_WIDTH_M
    from sensetwin.sensors.presets.tactile import pad_mount
    from sensetwin.sensors.tactile.pad_io import read_pad

    rig = read_pad(PAD_ASSET_BY_XENSE[False])
    coat = np.asarray(rig.mesh.vertices, np.float64)[rig.fabrication.coat]
    across, down = float(np.ptp(coat[:, 1])), float(np.ptp(coat[:, 0]))
    assert CUBE_SIDE > across, "the press has to land on a face, not wrap an edge"
    assert CUBE_SIDE > down, "the gel would hang past the object's top and bottom edges"
    entry = 2 * FRANKA_GRIPPER_OPEN_Q - 2 * float(rig.mesh.thickness) - CUBE_SIDE
    assert entry / 2 > 0.010, entry / 2
    gel_bottom = pad_mount("panda", False, True)[0][2] + 0.5 * down
    assert CUBE_HALF_HEIGHT > gel_bottom - FRANKA_PAD_FACE_MID, "the gel would stand in the table"
    assert PAD_FACE_WIDTH_M[False] < across, "the picture is narrower than the gel, so it cannot show a footprint"


def test_the_family_presses_its_own_gel_and_not_a_stranger_s() -> None:
    # The press is a *strain* of the gel: 2 mm is 29 % of the 6.93 mm Taccel pad the kit's number was measured on, but
    # 50 % of this family's 4 mm GelSight Mini, and at that depth the pad has nowhere to put the object — measured, the
    # jaw carried 40-52 N and squeezed a 15.6 g cube out of the grip. This pins the family's press inside the strain
    # the kit already trusts, and pins the width it produces to the gel's face rather than the jaw's.
    from sensetwin.envs.cube_plate.assets import CUBE_SIZE
    from sensetwin.envs.cube_plate.cfg import CubePlateCfg
    from sensetwin.envs.kit_geometry import cube_contact_radius, pad_standoff
    from sensetwin.sensors.presets.calibration import PAD_ASSET_BY_XENSE
    from sensetwin.sensors.tactile.pad_io import read_pad

    cfg = CubePlateCfg()
    thickness = float(read_pad(PAD_ASSET_BY_XENSE[False]).mesh.thickness)
    trust = 0.0013 / 0.0069253
    assert cfg.grasp_press < 0.002, "the kit's 2 mm is a different pad's strain"
    assert cfg.grasp_press / thickness <= trust + 1e-3
    gel_face = cfg.gripper_closed_q - pad_standoff(cfg.sensors.pads())
    assert abs(gel_face - (cube_contact_radius(CUBE_SIZE) - cfg.grasp_press)) < 1e-9
