"""Which object each cup spawn mode holds, and whether the pads can take its picture.

A die and a bar exist because a tactile picture needs an object whose edges are in frame, so the sizing cases and the
picture's own bounds are one subject; the rest is what each mode resolves to --- its spawner, its centre of mass and
the side height it derives. The grasp heights are `test_move_cup_mode_geometry.py` and the grip widths
`test_move_cup_grip_width.py`.
"""

from __future__ import annotations

import pytest

from tasks.move_cup.assets import (
    REFERENCE_CUP_SIDE_GRASP_HEIGHT,
    TABLE_HEIGHT,
    CupSpawnMode,
    cup_com_height_above_origin,
    cup_origin_to_top,
    cup_side_grasp_height,
    cup_spawn_z,
)
from tasks.move_cup.cfg import (
    GRASP_INTERFERENCE_SOLID,
    GRIPPER_OPEN_Q,
    MoveCupCfg,
    cup_grasp_width,
)

from _move_cup_geometry_scene import MODES


def test_a_cube_is_grasped_on_parallel_faces_so_its_press_can_exceed_the_error():
    """**Why the object changed.** The reference cup's press is not a choice: its wall caps it *below* the tool's error.

    Measured, the tool arrives **1.5-2 mm** off the object's axis while the cup's 2.283 mm wall caps the press at
    **0.783 mm** per side. The press is therefore smaller than the error, one pad carries the whole squeeze, the net
    contact is lateral, and the object is pushed out sideways — 12.6 mm in a single close, which a symmetric squeeze
    cannot do. A cube has vertical parallel faces and no shell, so its press is set by the force the controller's own
    criterion stops at, and the one requirement on it is that it exceed the error the tool actually has.

    The cup's *cone* is the second half of the same argument and is asserted here too: a squeeze on a surface that
    widens upward has a downward normal, so a downward slip makes the local radius smaller, which makes the grip weaker,
    which is a runaway. A cube's faces are vertical, so the only wedge is the one its corner provides.
    """
    from tasks.move_cup.assets import CUBE_SIDE
    from tasks.move_cup.cfg import GRASP_INTERFERENCE_SOLID, cup_contact_radius, cup_grasp_interference

    assert cup_origin_to_top(CupSpawnMode.CUBE) == pytest.approx(0.5 * CUBE_SIDE)
    assert cup_spawn_z(CupSpawnMode.CUBE) == pytest.approx(TABLE_HEIGHT + 0.5 * CUBE_SIDE)
    assert cup_contact_radius(CupSpawnMode.CUBE, "top") == pytest.approx(0.5 * CUBE_SIDE)
    assert cup_contact_radius(CupSpawnMode.CUBE, "side", 0.045) == pytest.approx(0.5 * CUBE_SIDE), (
        "a vertical face is at half the side at every height, so the approach cannot change the radius"
    )
    assert cup_grasp_interference(CupSpawnMode.CUBE) == pytest.approx(GRASP_INTERFERENCE_SOLID)
    assert cup_grasp_width(CupSpawnMode.CUBE) == pytest.approx(0.5 * CUBE_SIDE - GRASP_INTERFERENCE_SOLID)

    measured_centring_error = 1.5e-3
    assert cup_grasp_interference(CupSpawnMode.CUBE) > measured_centring_error, (
        "a press smaller than the error cannot put both pads on the object"
    )
    # The cup does not fail on press depth — it fails on *geometry*. Its rim is where the wall is thickest (3.8 mm of
    # material, so a 2.3 mm press) and that is exactly where a top-down grasp would close, but the lip is wider than the
    # pads can reach past, so the approach is impossible. The one approach the hand *can* make closes at 45 mm, where the
    # wall is 2.283 mm and the press is therefore 0.783 mm — below the error.
    from tasks.move_cup.assets import REFERENCE_CUP_SIDE_GRASP_HEIGHT

    assert cup_grasp_interference(CupSpawnMode.USD, "top") > measured_centring_error, "the rim would take the press"
    assert (
        cup_grasp_interference(CupSpawnMode.USD, "side", REFERENCE_CUP_SIDE_GRASP_HEIGHT) < measured_centring_error
    ), "and the approach that is reachable cannot, which is why one pad carried it and the object was pushed out"
    assert 0.0 < cup_grasp_width(CupSpawnMode.CUBE) < GRIPPER_OPEN_Q, "the cube must be reachable by the open channel"


def test_the_cube_fits_the_fingers_where_the_cup_does_not():
    """A 60 mm cube is grasped at 30 mm per jaw against a 40 mm range, and the pads' 21 mm face fits its wall.

    Both are consequences of :data:`~tasks.move_cup.assets.CUBE_SIDE`, and both are the reason it is 60 mm: a smaller
    cube would put the pads' contact face over its top edge, and a larger one would spend the fingers' range.
    """
    from tasks.move_cup.assets import CUBE_SIDE

    from hardware.robots.franka import FRANKA_GRIPPER_OPEN_Q

    assert 0.0 < 0.5 * CUBE_SIDE < FRANKA_GRIPPER_OPEN_Q, "the cube's half-side has to fit one finger's range"
    assert 0.021 < CUBE_SIDE, "the pads are 21 mm tall, so their face has to fit inside one wall"


def test_the_die_is_sized_by_the_picture_the_pads_can_take_and_not_by_the_hand():
    """A gel pad photographs a **31.67 mm** window, and the die is the cube made to fit inside it.

    Two measured bounds, and the die is inside both. A pad's picture is its grid's own field of view — ``PadGrid``'s
    400 px at 79.375 um, i.e. ``(width - 1) * pixel_size`` — so an object **wider** than that covers the gel and the
    picture carries the gel's own squeeze instead of the object's shape; and the pads' flat face is **17.56 mm** tall in
    a top grasp, so an object **narrower** than that puts the face over its edge rather than on it. What the two bounds
    buy is the object's own **print** in the picture and not an edge of it, which is what a plane is
    (``tests/tools/test_diag_tactile.py``, and the numbers in `docs/04-hardware` §14.4). The cube is outside
    the first bound by 28 mm, which is why a tactile image of an object's shape needs a second object at all.

    And that object is a second *name* rather than a size beside the mode, because every height this family derives is
    already resolved through the mode: a size carried separately is one a caller can forget to thread, and the failure
    would be a grasp aimed at where a 60 mm cube's face used to be.
    """
    from hardware.robots.franka import FRANKA_PAD_FACE_BELOW_TOOL, top_grasp_patch
    from hardware.sensors.pad import PadGrid
    from tasks.kit import BAR_SIZE, CUBE_SIDE, DIE_GRASP_CLEARANCE, DIE_SIDE
    from tasks.move_cup.assets import BOX_MODES, cup_box_size, cup_grasp_height, cup_object_cfg
    from tasks.move_cup.cfg import cup_contact_radius

    grid = PadGrid()
    across = (grid.width - 1) * grid.pixel_size
    face = FRANKA_PAD_FACE_BELOW_TOOL[1] - FRANKA_PAD_FACE_BELOW_TOOL[0]
    assert face < DIE_SIDE < across < CUBE_SIDE, (
        f"the pads' face is {face * 1e3:.2f} mm, the die {DIE_SIDE * 1e3:.1f} mm, the picture {across * 1e3:.2f} mm and "
        f"the cube {CUBE_SIDE * 1e3:.1f} mm"
    )
    assert (across - DIE_SIDE) / 2 > 0.003, "the die's own print has to land inside the picture, not at its rim"
    assert DIE_SIDE - face > 0.007, "and the pads' face inside the die, or the press overhangs the edge it presses"

    assert BOX_MODES == (CupSpawnMode.CUBE, CupSpawnMode.DIE, CupSpawnMode.BAR)
    assert cup_box_size(CupSpawnMode.CUBE) == (CUBE_SIDE,) * 3
    assert cup_box_size(CupSpawnMode.DIE) == (DIE_SIDE,) * 3
    assert cup_box_size(CupSpawnMode.BAR) == BAR_SIZE
    assert cup_object_cfg("yellow", CupSpawnMode.DIE).spawn.size == pytest.approx((DIE_SIDE,) * 3)

    # Everything else follows from the mode, which is the whole claim: the die is the same solid one size down, so its
    # spawn height, its radius and its closed width are the cube's own formulas at 25 mm.
    assert cup_origin_to_top(CupSpawnMode.DIE) == pytest.approx(0.5 * DIE_SIDE)
    assert cup_spawn_z(CupSpawnMode.DIE) == pytest.approx(TABLE_HEIGHT + 0.5 * DIE_SIDE)
    assert cup_contact_radius(CupSpawnMode.DIE) == pytest.approx(0.5 * DIE_SIDE)
    assert cup_grasp_width(CupSpawnMode.DIE) == pytest.approx(0.5 * DIE_SIDE - GRASP_INTERFERENCE_SOLID)

    # ... and the top grasp the die does take puts the pads' window on its face, which the cube's own clearance does not
    # (`test_the_die_is_grasped_at_the_cube_s_own_tool_height_...`); here it is only the window's *ends* that are checked.
    low, high = top_grasp_patch(cup_grasp_height(CupSpawnMode.DIE, DIE_GRASP_CLEARANCE))
    assert -0.5 * DIE_SIDE <= low < high <= 0.5 * DIE_SIDE


def test_a_die_is_grasped_with_the_pads_window_centred_on_it_and_the_cube_is_not():
    """A top grasp contacts a fixed window below the tool point, and *where that window lands* is the whole grip.

    ``CUBE_GRASP_CLEARANCE`` reads as "23.73 mm above the object's top face", and that reading is what puts a die's pads
    through the table: 23.73 mm above a 25 mm die is 36.23 mm above its origin, which lands the pads' 17.56 mm window at
    **-17.5 to +0.06 mm** — with its top edge on the die's own middle and its lower **5.0 mm** below the die's bottom.
    The reading that generalises is the window's own, and the two objects take **opposite** ones of it because their
    heights decide which they can take: the window is 36 % of a cube's face, so a cube can be grasped with the whole of
    it *above* the mass, and it is 70 % of a die's, so a die cannot. The die's height is therefore the window's midpoint,
    **44.95 mm** (:data:`hardware.robots.franka.FRANKA_PAD_FACE_MID`), which centres the window on the die's middle —
    the *centred* reading, which is what a short object can take. Measured, a 25 mm die squeezed between two 40 mm pads
    with one edge loaded **tilts** instead of pressing flat: one pad read the upper half of its own face and the other the
    lower half, with no edge of the die in either picture.
    """
    from hardware.robots.franka import FRANKA_PAD_FACE_MID, top_grasp_palm_clearance, top_grasp_patch
    from tasks.kit import CUBE_GRASP_CLEARANCE, DIE_GRASP_CLEARANCE, DIE_SIDE
    from tasks.move_cup.assets import cup_grasp_height

    cube = cup_grasp_height(CupSpawnMode.CUBE, CUBE_GRASP_CLEARANCE)
    die = cup_grasp_height(CupSpawnMode.DIE, DIE_GRASP_CLEARANCE)
    assert die == pytest.approx(FRANKA_PAD_FACE_MID), "the die's window is centred on the die's own middle"
    assert cube - die == pytest.approx(0.00878), "and the cube's puts the window's lower edge on its own middle"

    for mode, clearance in ((CupSpawnMode.CUBE, CUBE_GRASP_CLEARANCE), (CupSpawnMode.DIE, DIE_GRASP_CLEARANCE)):
        half = cup_origin_to_top(mode)
        height = cup_grasp_height(mode, clearance)
        low, high = top_grasp_patch(height)
        assert low >= -half and high <= half, f"{mode}: the pads' window is not on the object's face"
        assert low <= 0.0 <= high, f"{mode}: the window does not reach the mass the object hangs from"
        assert top_grasp_palm_clearance(height, half) > 0.010, f"{mode}: the palm is inside the object's top"

    # The one number that separates the two objects' grasps, and the one that is invisible until the object is small: how
    # the window sits about the object's middle. A die cannot take the cube's reading, and this is what says so.
    low, high = top_grasp_patch(die)
    assert low == pytest.approx(-high), "the die's window is centred on its centre of mass, so the load is too"
    assert 0.5 * DIE_SIDE - high > 0.003, "and it is inside the die's face on both sides rather than over an edge"
    assert top_grasp_patch(cube) == pytest.approx((0.0, 0.01756), abs=1e-5), (
        "the cube's window really is the one-sided reading, so the die's centring is fixing something"
    )

    # And the cube's clearance really is one a die cannot take, so the die's own is not a distinction without one.
    through_the_table = top_grasp_patch(cup_grasp_height(CupSpawnMode.DIE, CUBE_GRASP_CLEARANCE))[0]
    assert through_the_table < -0.5 * DIE_SIDE, (
        f"the cube's clearance puts the die's window at {through_the_table * 1e3:+.2f} mm, inside its own face, so this "
        "test is not about the bug it was written for"
    )


def test_the_bar_is_shaped_so_that_a_picture_carries_its_edges():
    """Three numbers, three requirements, and a picture that can hold all of them.

    A pad's picture is 31.67 mm across and is centred on the *pad's own origin*, so a picture of an object's shape needs
    that object's edges inside it — and, because the object rests on the table, its lower edge cannot be inside the
    picture without the pad's own lower edge being through the table. That is not a tuning problem: a 40 mm pad whose
    picture is 31.67 mm has its lower edge **4.16 mm** below the picture's, so the two can never both clear, at any grasp
    height, for any object shorter than the picture. A bar *taller* than the picture has no lower edge in frame — and at
    its own grasp height its **top** edge lands **3.79 mm** inside the picture, which is the third edge an object of this
    shape shows.
    """
    from hardware.robots.franka import FRANKA_PAD_FACE_BELOW_TOOL, top_grasp_palm_clearance
    from hardware.sensors.pad import PadGrid
    from tasks.kit import BAR_GRASP_CLEARANCE, BAR_SIZE, CUBE_SIDE
    from tasks.move_cup.assets import cup_box_size, cup_grasp_height, cup_object_cfg
    from tasks.move_cup.cfg import cup_contact_radius

    assert cup_box_size(CupSpawnMode.BAR) == BAR_SIZE
    assert BAR_SIZE[0] == BAR_SIZE[1] < BAR_SIZE[2] == CUBE_SIDE, "a bar: square across the jaws, and as tall as the cube"
    assert cup_object_cfg("yellow", CupSpawnMode.BAR).spawn.size == pytest.approx(BAR_SIZE)

    grid = PadGrid()
    across = (grid.width - 1) * grid.pixel_size
    face = FRANKA_PAD_FACE_BELOW_TOOL[1] - FRANKA_PAD_FACE_BELOW_TOOL[0]
    assert face < BAR_SIZE[0] < across, (
        f"the bar is {BAR_SIZE[0] * 1e3:.1f} mm across a picture of {across * 1e3:.2f} mm and a face of "
        f"{face * 1e3:.2f} mm: its edges are in frame and the press stays on it"
    )
    assert cup_contact_radius(CupSpawnMode.BAR) == pytest.approx(0.5 * BAR_SIZE[1]), "the radius is across the closing axis"

    # In the rows: the picture spans `across` about the pad's origin, 27 mm below the tool point, and the bar's top edge
    # is `grasp height` less its own half-height below it.
    height = cup_grasp_height(CupSpawnMode.BAR, BAR_GRASP_CLEARANCE)
    assert height == pytest.approx(0.04495), "the window's midpoint on the bar's own middle"
    # The palm's lowest vertex then stands 7.38 mm above the bar's top, against the cube's 16.16 mm — less, and clear.
    assert top_grasp_palm_clearance(height, 0.5 * BAR_SIZE[2]) == pytest.approx(0.00738, abs=1e-4)
    top_edge = height - 0.5 * BAR_SIZE[2]
    picture_top = 0.027 - across / 2
    assert top_edge > picture_top, "the bar's top edge is below the picture's top edge, so it is in frame"
    assert (top_edge - picture_top) * 1e3 == pytest.approx(3.79, abs=0.01)


def test_every_object_records_its_own_centre_of_mass():
    """Measured off the built model, and different for every mode for a reason.

    A cube and a proxy cylinder are spawned centred with a uniform density, so their centre of mass *is* their origin;
    the reference cup's origin is at its base and its mass sits **50.62 mm** up it. Every height this task expresses
    "above the origin" therefore means a different thing per mode, which is what made the shared 45 mm side-grasp
    constant a silent 45 mm error on two of the three.
    """
    assert cup_com_height_above_origin(CupSpawnMode.CUBE) == pytest.approx(0.0)
    assert cup_com_height_above_origin(CupSpawnMode.PROXY) == pytest.approx(0.0)
    assert cup_com_height_above_origin(CupSpawnMode.USD) == pytest.approx(0.05062, abs=1e-5)
    assert REFERENCE_CUP_SIDE_GRASP_HEIGHT < cup_com_height_above_origin(CupSpawnMode.USD)


@pytest.mark.parametrize("mode", MODES)
def test_a_derived_side_grasp_height_spans_the_objects_own_mass_and_clears_the_table(mode: CupSpawnMode):
    """The one invariant a side grasp has to satisfy, for every object — and the 0/8 versus 8/8 it was measured against.

    A side grasp closes *along* the approach axis, so this height is the contact height and the palm is behind the
    fingers: it is free, and therefore it is the lever that can put the pads on the mass the object hangs from. It used
    to be one number for every mode, and 45 mm above a *centred* cylinder's origin is its rim: the proxy cylinder scored
    **0/8** there with a hand-relative slip of **254.34 mm**, and **8/8** with **3.87 mm** at its centre.
    """
    from hardware.robots.franka import FRANKA_PAD_HALF_SPAN_SIDE, FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE

    height = cup_side_grasp_height(mode)
    assert MoveCupCfg(cup_spawn_mode=str(mode), grasp_approach="side").side_grasp_height == pytest.approx(height)
    com = cup_com_height_above_origin(mode)
    low, high = height - FRANKA_PAD_HALF_SPAN_SIDE[0] - com, height + FRANKA_PAD_HALF_SPAN_SIDE[1] - com
    assert low <= 0.0 <= high, f"{mode}: the pads span {low * 1000:+.2f}..{high * 1000:+.2f} mm about the CoM"

    # The number this field used to carry for *every* mode has to fail that invariant on the primitives, or the
    # derivation is not fixing anything and the measured 0/8 versus 8/8 was about something else.
    if mode is not CupSpawnMode.USD:
        old_low = REFERENCE_CUP_SIDE_GRASP_HEIGHT - FRANKA_PAD_HALF_SPAN_SIDE[0] - com
        assert old_low > 0.0, (
            f"{mode}: the shared {REFERENCE_CUP_SIDE_GRASP_HEIGHT * 1000:.0f} mm constant spans the centre of mass, "
            "so this test is not about the bug it was written for"
        )

    palm = height - FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE + cup_spawn_z(mode)
    assert palm > 0.0, f"{mode}: the palm's lowest vertex is {palm * 1000:+.2f} mm relative to the table"

    # An explicit height still wins, so a sweep keeps its control arm.
    assert MoveCupCfg(cup_spawn_mode=str(mode), grasp_approach="side", side_grasp_height=0.030).side_grasp_height == (
        pytest.approx(0.030)
    )


def test_the_rod_is_a_cylinder_and_a_solid_at_once():
    """The one mode whose object a pad touches along a **line**, and the two questions that follow from its shape.

    A rod is a cylinder, so the spawner it needs is the proxy's rather than the box's — and it is a *solid*, so the press
    it takes is the solid one: two different classifications of one mode, which is why :data:`SOLID_MODES` exists beside
    :data:`BOX_MODES`. What the mode resolves to is therefore the die's grasp geometry (25 mm across the jaws, its middle
    30 mm up) on the proxy's own spawner.

    **What the mode does not do is survive the pads, and that is measured rather than hoped.** With the shipped tactile
    sheet the rod is lost at control step **141** — the die's own 142 and the bar's 135 — so the curve is not the lever a
    corner was suspected to be (`docs/04-hardware` §14.4).
    """
    from hardware.robots.franka import FRANKA_PAD_FACE_MID
    from tasks.kit import GRASP_INTERFERENCE_SOLID, ROD_GRASP_CLEARANCE
    from tasks.move_cup.assets import (
        BOX_MODES,
        ROD_HEIGHT,
        ROD_RADIUS,
        SOLID_MODES,
        cup_box_size,
        cup_grasp_height,
        cup_object_cfg,
        cup_origin_to_top,
        cup_rod_size,
        cup_side_grasp_height,
        cup_spawn_z,
        top_grasp_straddles_mass,
    )
    from tasks.move_cup.cfg import cup_contact_height, cup_contact_radius, cup_grasp_interference, cup_grasp_width

    assert cup_rod_size(CupSpawnMode.ROD) == (ROD_RADIUS, ROD_HEIGHT)
    assert CupSpawnMode.ROD not in BOX_MODES, "a rod is not a box: the size it needs is a radius and a height"
    assert CupSpawnMode.ROD in SOLID_MODES, "but it is a solid, so a pad presses it by the solid interference"

    spawn = cup_object_cfg("yellow", CupSpawnMode.ROD).spawn
    assert type(spawn).__name__ == "CylinderCfg", "the proxy cylinder's own spawner, at this mode's size"
    assert (spawn.radius, spawn.height) == (ROD_RADIUS, ROD_HEIGHT)

    # Centred on its origin, and 60 mm tall, so the die's own heights come back with the bar's own clearance.
    assert cup_origin_to_top(CupSpawnMode.ROD) == pytest.approx(0.5 * ROD_HEIGHT)
    assert cup_spawn_z(CupSpawnMode.ROD) == pytest.approx(
        cup_spawn_z(CupSpawnMode.CUBE) - 0.5 * cup_box_size(CupSpawnMode.CUBE)[2] + 0.5 * ROD_HEIGHT
    )
    assert top_grasp_straddles_mass(CupSpawnMode.ROD), "60 mm is inside the 74.76 mm the pads can straddle"
    assert cup_grasp_height(CupSpawnMode.ROD, ROD_GRASP_CLEARANCE) == pytest.approx(FRANKA_PAD_FACE_MID)

    # The grip: one radius, taken where the cylinder is widest — which for a standing rod is every height.
    assert cup_contact_radius(CupSpawnMode.ROD) == pytest.approx(ROD_RADIUS)
    assert cup_contact_height(CupSpawnMode.ROD) == pytest.approx(0.5 * ROD_HEIGHT)
    assert cup_grasp_interference(CupSpawnMode.ROD) == pytest.approx(GRASP_INTERFERENCE_SOLID)
    assert cup_grasp_width(CupSpawnMode.ROD) == pytest.approx(ROD_RADIUS - GRASP_INTERFERENCE_SOLID)

    # And a rod is tall enough to be grasped from the side, where the die is refused: the palm's own table clearance puts
    # a side grasp 7 mm above the rod's origin, well inside its 30 mm to the nearest end.
    assert 0.0 < cup_side_grasp_height(CupSpawnMode.ROD) < 0.5 * ROD_HEIGHT


def test_a_mode_spelled_as_its_own_name_is_the_same_mode():
    """Every geometry helper reads a mode the way the config field states it, which is a *string*.

    ``MoveCupCfg.cup_spawn_mode`` is a `str` — a config class carries names — so each of these helpers is reachable with
    one, and where a helper compares identity the two spellings are not interchangeable. Measured before
    ``as_spawn_mode``: ``cup_box_size("die")`` matched neither the die nor the bar and fell through to the benchmark
    cube, so it answered a **60 mm** box for a **25 mm** one, silently — the same wrong object that :data:`BOX_MODES`'
    three modes exist to keep apart, and the same failure the recorder's own object handling was fixed for twice.
    """
    from tasks.kit import DIE_SIDE
    from tasks.move_cup.assets import (
        CupSpawnMode,
        as_spawn_mode,
        cup_box_size,
        cup_com_height_above_origin,
        cup_grasp_height,
        cup_origin_to_top,
        cup_rod_size,
        cup_side_grasp_height,
        cup_spawn_z,
        top_grasp_straddles_mass,
    )
    from tasks.move_cup.cfg import cup_contact_height, cup_contact_radius, cup_grasp_interference, cup_grasp_width

    helpers = (
        cup_box_size,
        cup_rod_size,
        cup_com_height_above_origin,
        cup_side_grasp_height,
        top_grasp_straddles_mass,
        cup_origin_to_top,
        cup_spawn_z,
        cup_contact_radius,
        cup_contact_height,
        cup_grasp_interference,
        cup_grasp_width,
    )
    assert as_spawn_mode("die") is CupSpawnMode.DIE, "a name and a mode are the same thing"
    assert as_spawn_mode(CupSpawnMode.ROD) is CupSpawnMode.ROD
    with pytest.raises(ValueError):
        as_spawn_mode("dice")
    for mode in CupSpawnMode:
        for helper in helpers:
            named = helper(str(mode.value))
            enum = helper(mode)
            assert named == enum, f"{helper.__name__} answers {named!r} for {mode.value!r} and {enum!r} for the enum"

    # The two that take a clearance, whose regimes differ by mode.
    for mode in (CupSpawnMode.CUBE, CupSpawnMode.DIE, CupSpawnMode.BAR, CupSpawnMode.ROD):
        assert cup_grasp_height(str(mode.value), 0.018) == cup_grasp_height(mode, 0.018)
    assert cup_box_size("die") == (DIE_SIDE,) * 3, "a 25 mm die is a 25 mm box, named or not"
