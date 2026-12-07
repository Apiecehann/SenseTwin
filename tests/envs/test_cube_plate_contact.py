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


def test_the_cube_is_small_enough_for_a_pad_to_see_and_tall_enough_to_lift() -> None:
    # Two bounds, one on each side. The pad's 31.67 mm picture has to carry the whole footprint, and the pads' face —
    # centred on the cube — hangs 8.78 mm below the object's centre, so the half-height *is* the table clearance.
    from sensetwin.envs.cube_plate.assets import CUBE_HALF_HEIGHT, CUBE_SIDE
    from sensetwin.robots.franka import FRANKA_PAD_FACE_BELOW_TOOL, FRANKA_PAD_FACE_MID

    assert CUBE_SIDE < 0.03167
    clearance = CUBE_HALF_HEIGHT - (FRANKA_PAD_FACE_BELOW_TOOL[1] - FRANKA_PAD_FACE_MID)
    assert clearance > 0.003, clearance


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
