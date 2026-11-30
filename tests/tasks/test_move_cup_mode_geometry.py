"""Grasp geometry derived from the object, in both cup spawn modes.

**Why this file exists.** Three numbers the scripted tier rests on are secretly properties of the *object*, and each
was written as a fixed constant derived from the proxy cylinder:

* the **grasp height**, which is "the cup's top plus :data:`~tasks.move_cup.cfg.GRASP_HAND_CLEARANCE`". Expressed
  relative to the cup's *origin* it is 45 mm for a proxy — whose origin is its centre — and 92.5 mm for a reference cup,
  whose origin is its base. One constant cannot be both, and the failure is silent: the tool is simply 47 mm below
  where it should be, which is inside the object;
* the **grip width**, which is "the radius the pads close around, less the interference". The proxy is 30 mm wide, the
  reference cup's lip is 34 mm, so one constant commands 4 mm of interference on one object and 8 mm on the other —
  twice the design point, and at this contact's ~94 kN/m roughly four times the grip force;
* the **spawn height**, which already knew about the origin difference (:func:`~tasks.move_cup.assets.cup_spawn_z`) and
  was the only one that did.

So the tests here pin the *requirement* — a grasp point that clears the rim, a grip width that follows the radius —
rather than the two literals that happen to satisfy it, and pin the literals too, because changing either should be a
decision rather than a drift.

**What is being guarded against.** The specific bug this replaced was a *dead* override: ``tools/diag_grasp.py`` set
``cfg.actions.gripper_action.close_command_expr`` and ``...close_step``, attribute names that stopped existing when the
gripper became a width channel. Assigning an unknown attribute to a configclass is legal and silent, so a whole
"width sweep" (five values, five episodes each) ran against one unchanged width and was reported as a negative
result. The last test here exists so that a field which is not authoritative is a failure rather than a footnote.

**What lives where.** The grip the pads close to and the press they stop at are `test_move_cup_grip_width.py`;
the object each mode spawns, its size and the picture the pads can take are `test_move_cup_objects.py`; and the
modes and the `_cfg` builder every file here opens with are `_move_cup_geometry_scene.py`.
"""

from __future__ import annotations

import pytest

from hardware.robots.franka import FRANKA_PAD_FACE_BELOW_TOOL, FRANKA_PAD_FACE_MID
from tasks.move_cup.assets import (
    CUBE_SIDE,
    CUP_HEIGHT,
    CUP_RADIUS,
    REFERENCE_CUP_HEIGHT,
    REFERENCE_CUP_RIM_RADIUS,
    REFERENCE_CUP_SIDE_GRASP_HEIGHT,
    TABLE_HEIGHT,
    CupSpawnMode,
    cup_com_height_above_origin,
    cup_origin_to_top,
    cup_side_grasp_height,
    cup_spawn_z,
    top_grasp_straddles_mass,
)
from tasks.move_cup.cfg import (
    CUBE_GRASP_CLEARANCE,
    GRASP_HAND_CLEARANCE,
    GRASP_INTERFERENCE_SOLID,
    GRIPPER_OPEN_Q,
    MoveCupCfg,
    MoveCupPlayCfg,
    cup_grasp_width,
)

from _move_cup_geometry_scene import _cfg


def test_each_approach_gets_a_ready_pose_with_a_branch_to_its_grasp():
    """The starting pose decides which IK branch exists, so it is an approach property rather than a robot constant.

    Measured: from the shipped reach-down pose the wrist turns ~100 degrees towards a horizontal hand and then stops,
    with ``panda_joint6`` on its hard upper limit, leaving the hand 382-680 mrad short of aimed. From the side-ready
    pose the same target reaches 28.5 mrad. This test is what stops the two from being silently crossed — the failure
    is not an exception, it is a hand that never quite points the right way.
    """
    from hardware.robots.franka import FRANKA_GRASP_READY_JOINT_POS, FRANKA_SIDE_READY_JOINT_POS

    top = MoveCupCfg(grasp_approach="top")
    side = MoveCupCfg(grasp_approach="side")
    assert top.grasp_ready_joint_pos == FRANKA_GRASP_READY_JOINT_POS
    assert side.grasp_ready_joint_pos == FRANKA_SIDE_READY_JOINT_POS
    assert side.grasp_ready_joint_pos != top.grasp_ready_joint_pos
    # Both must still cover the whole arm plus the gripper, or the unset joints silently take the asset's defaults.
    for cfg in (top, side):
        named = [key for key in cfg.grasp_ready_joint_pos if key.startswith("panda_joint")]
        assert len(named) == 7, f"{cfg.grasp_approach} does not pin all seven arm joints"
        assert "panda_finger_joint.*" in cfg.grasp_ready_joint_pos


def test_an_explicit_ready_pose_survives_and_is_copied():
    """An override is a decision; and each config must own its dict, since the class-level defaults are shared."""
    explicit = MoveCupCfg(grasp_approach="side", grasp_ready_joint_pos={"panda_joint2": -0.1})
    assert explicit.grasp_ready_joint_pos == {"panda_joint2": -0.1}

    first, second = MoveCupCfg(grasp_approach="side"), MoveCupCfg(grasp_approach="side")
    first.grasp_ready_joint_pos["panda_joint2"] = 9.9
    assert second.grasp_ready_joint_pos["panda_joint2"] != 9.9, "the two configs share one dict"


def test_an_unknown_approach_is_rejected():
    with pytest.raises(ValueError, match="grasp_approach"):
        MoveCupCfg(grasp_approach="overhand")


@pytest.mark.parametrize("mode", [CupSpawnMode.CUBE, CupSpawnMode.USD])
def test_the_grasp_point_clears_the_rim_by_the_hand_clearance(mode: CupSpawnMode):
    """The requirement: in *world* coordinates the tool point sits the hand clearance above the cup's top.

    This is the statement the scripted tier's collision history earned — the finger origins are the bottom of the palm,
    so a grasp point level with the rim is also palm-level-with-the-rim, which drives the cup through the table while
    the jaw-only contact sensor reports nothing. Stated in the world rather than relative to the origin, it is the same
    requirement for both objects; relative to the origin it is two different numbers.

    The cube's clearance is its own (:data:`~tasks.move_cup.cfg.CUBE_GRASP_CLEARANCE`) because a solid object's height
    is fixed by where the pads' flat face lands on it as well as by the palm — see that constant for the rule and the
    sweep it was measured on. The height is free of the *task score*: the paired 16-layout design reads 16/16 at the
    shipped height and 16/16 for the cylinder at its own, so that score separates neither the heights nor the objects.

    **The proxy cylinder is not in this test.** For a 90 mm object the clearance is not what sets the height: the pads'
    face cannot straddle its centre of mass at all, so the height comes from putting the face as high on the object as
    it goes, and the palm clearance that results (28.6 mm) is a consequence rather than the requirement. See
    :func:`test_a_top_grasp_is_placed_where_the_object_can_actually_be_held`.
    """
    from tasks.move_cup.cfg import CUBE_GRASP_CLEARANCE

    cfg = _cfg(mode)
    clearance = CUBE_GRASP_CLEARANCE if mode is CupSpawnMode.CUBE else GRASP_HAND_CLEARANCE
    top = cup_spawn_z(mode) + cup_origin_to_top(mode)
    assert cfg.grasp_z_offset == pytest.approx(cup_origin_to_top(mode) + clearance)
    assert cup_spawn_z(mode) + cfg.grasp_z_offset - top == pytest.approx(clearance)


def test_the_cube_is_grasped_where_the_pads_clear_its_mass():
    """The rule and the measurement: 53.73 mm, the pads' window's lower edge on the cube's own middle.

    Both halves are asserted because the reason for the split from the cup is the *number*, not the structure: the
    palm's lowest collision vertex is 7.57 mm below the tool point and the pads' flat face is 36.17-53.73 mm below it,
    both measured in the grasp pose. The cup's rule — level with the top plus a clearance — is about the palm; the
    cube's is about the window, and 53.73 mm is the lowest height at which the whole of it is above the mass the cube
    hangs from, leaving the palm **16.16 mm** clear of the cube's top.

    Measured over the coupled tactile play cycle's carry, the window crossing the mass is what the object's **slide** in
    the hand pays for *while the coat cannot follow its frame*: at the material's own viscosity the old 48 mm — whose
    lower edge is 5.73 mm *below* the mass — slid **10.626-10.731 mm** over the first 60 lift steps against
    **6.363-6.449 mm** here, and the same recording reads **5.31 deg about the free axis and 1.40 deg across it** there
    against **4.51** and **0.10 deg** here. At the **29.76 Pa s** a carrying sheet states, both heights read the same —
    **0.735 mm** at 48 mm against **0.749 mm** here — so the height is a *geometry*, the window clearing the mass the
    object hangs from, and the viscosity is what the slide turns on (`docs/04-hardware` §14.2).
    """
    from tasks.move_cup.cfg import CUBE_GRASP_CLEARANCE

    cfg = _cfg(CupSpawnMode.CUBE)
    assert cfg.grasp_z_offset == pytest.approx(0.05373)
    assert CUBE_GRASP_CLEARANCE > GRASP_HAND_CLEARANCE, "the cube needs more room than the cup's clearance leaves it"
    assert cfg.grasp_z_offset > cup_origin_to_top(CupSpawnMode.CUBE) + GRASP_HAND_CLEARANCE


def test_the_two_modes_resolve_different_grasp_heights():
    """The origins differ, so the same clearance is a different tool height in each mode — and one of them now isn't the
    clearance at all: a 90 mm cylinder cannot be straddled, so its grasp moves to the pads' top bite.

    The reference cup keeps the palm-clearing height it has always had, because for *it* the top bite would land the
    pads on the straight lip that makes its top-down grasp impossible in the first place.
    """
    assert _cfg(CupSpawnMode.USD).grasp_z_offset == pytest.approx(REFERENCE_CUP_HEIGHT + GRASP_HAND_CLEARANCE)
    assert _cfg(CupSpawnMode.USD).grasp_z_offset == pytest.approx(0.1025)
    assert _cfg(CupSpawnMode.PROXY).grasp_z_offset == pytest.approx(
        0.5 * CUP_HEIGHT + FRANKA_PAD_FACE_BELOW_TOOL[0], abs=1e-6
    )
    assert _cfg(CupSpawnMode.PROXY).grasp_z_offset == pytest.approx(0.0812, abs=5e-5)


def test_an_explicit_grasp_height_survives_the_derivation():
    """``tools/diag_grasp.py --grasp-z`` sweeps this field, so it has to win over the derived value, not lose to it."""
    cfg = MoveCupPlayCfg(grasp_z_offset=0.071)
    assert cfg.grasp_z_offset == pytest.approx(0.071)


def test_the_release_keeps_the_grasp_height_and_that_is_an_identity_not_a_conflation():
    """``grasp_z_offset`` is the tool's height above the object's *origin*, so that origin ends up the same distance
    below the tool at the goal — for a wedged object and a hanging one alike.

    Separating the two was tried, on the argument that a raised grasp would leave the object inside the gripper at the
    goal, and measured on the same eight pinned layouts: the proxy cylinder at the top bite releases at **4/8** with the
    heights coupled and **0/12** with the release moved to the pads' face midpoint, where the object's origin lands
    **34 mm below the goal** and its base 79 mm below the table. The arithmetic is the identity above; the mistake was
    reading a hanging object as though its mass sat at the pads' face, the way a wedged one's does.

    ``ManipulationTaskCfg.place_z_offset`` is a **different** separation and does not reopen this one: it moves the whole
    goal — the object's origin, the release and the retreat together — up by the height of the surface the *reference*
    object stands on, which is what setting an object down on a plate needs and what a task on one flat table states as
    ``0``. This family states 0, and the identity above is what that buys.
    """
    cfg = _cfg(CupSpawnMode.PROXY)
    assert cfg.grasp_z_offset == pytest.approx(0.0812, abs=5e-5)
    assert cfg.place_z_offset == pytest.approx(0.0), (
        "this family's goal is its reference cup's own height on the table; a raised goal is a different task"
    )


def test_a_die_is_top_grasped_or_not_at_all():
    """The refusal, and the arithmetic behind it: no side height both clears the table and reaches a 25 mm die.

    A side grasp's palm hangs ``FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE`` = 32 mm below the tool point and this task keeps
    5 mm of air under it, so the tool can never come below 37 mm above the table — 24.5 mm above a die's origin. The pads
    span 11 mm below the tool height, so their lowest reach is 13.5 mm, which is **above the die's 12.5 mm top**. The
    close would find nothing, and the recording would read as a controller that cannot grip rather than as a task asked
    for an impossible approach.
    """
    from hardware.robots.franka import FRANKA_PAD_HALF_SPAN_SIDE

    with pytest.raises(ValueError) as refused:
        MoveCupCfg(cup_spawn_mode="die", grasp_approach="side")
    assert "top" in str(refused.value), "the refusal has to name the approach a die does take"

    reach = cup_side_grasp_height(CupSpawnMode.DIE) - FRANKA_PAD_HALF_SPAN_SIDE[0]
    top = cup_origin_to_top(CupSpawnMode.DIE)
    assert reach > top, (
        f"the pads' lowest reach is {reach * 1e3:.1f} mm against a {top * 1e3:.1f} mm top, so the refusal is about "
        "this geometry rather than about a preference"
    )
    assert MoveCupCfg(cup_spawn_mode="die", grasp_approach="top").grasp_z_offset == pytest.approx(0.04495)


def test_the_proxy_geometry_is_unchanged_except_where_the_measurement_moved_it():
    """A guard on the change itself: adopting the reference cup must not move the proxy's numbers.

    Its **grip** and its spawn height are untouched. Its *grasp height* is not, and that is this round's finding: the
    55 mm it used to carry was the palm's clearance — the lowest height that keeps the palm out of the cylinder's top —
    which put the pads' whole face above the object's centre of mass with 1.27 mm of restoring lever, against the derived
    height's 27.44 mm. Measured over eight pinned layouts when the change was made, that height scored 1/8 and the top
    bite 4/8; on the shipped code the 16-layout paired design reads **16/16** at both, so what separates them is where
    the window lands and not a rate.
    """
    cfg = _cfg(CupSpawnMode.PROXY)
    assert cfg.gripper_closed_q == pytest.approx(0.026)
    assert cup_spawn_z(CupSpawnMode.PROXY) == pytest.approx(TABLE_HEIGHT + 0.5 * CUP_HEIGHT)
    assert cfg.grasp_z_offset == pytest.approx(0.5 * CUP_HEIGHT + FRANKA_PAD_FACE_BELOW_TOOL[0], abs=1e-6)


def test_a_top_grasp_is_placed_where_the_object_can_actually_be_held():
    """The branch, on all three objects, with the measurement behind each arm.

    Two readings of the pads' fixed window hold an object and one does not. The window **wholly above the mass** is the
    better one where the object is short enough for it: the object hangs from the grip instead of balancing on it, which
    is the cube's 53.73 mm — measured at the material's own viscosity, its slide in the hand over the first 60 lift steps
    is **6.363-6.449 mm** there against **10.626-10.731 mm** with the window crossing the mass at 48 mm, while at the gel
    a carrying sheet states the same seven heights span **0.62-1.18 mm** with no trend. The cylinder is too tall for that
    reading, so its own height is the highest bite the hand reaches — and on the **16-layout paired design** that height
    and the palm-clearance height it replaced both read **16/16**, so the rates that once ordered the two (4/8 against
    1/8 on eight pinned layouts) do not reproduce on the shipped code and the geometry is what decides.
    """
    from hardware.robots.franka import top_grasp_patch

    cube = _cfg(CupSpawnMode.CUBE)
    assert top_grasp_straddles_mass(CupSpawnMode.CUBE)
    assert cube.grasp_z_offset == pytest.approx(0.05373)
    assert top_grasp_patch(cube.grasp_z_offset)[0] >= 0.0, "the cube's window is wholly above the mass it hangs from"

    proxy = _cfg(CupSpawnMode.PROXY)
    assert not top_grasp_straddles_mass(CupSpawnMode.PROXY)
    assert proxy.grasp_z_offset == pytest.approx(0.5 * CUP_HEIGHT + FRANKA_PAD_FACE_BELOW_TOOL[0], abs=1e-6)
    assert proxy.grasp_z_offset > 0.5 * CUP_HEIGHT + GRASP_HAND_CLEARANCE, "the clearance height is not the answer here"

    cup = _cfg(CupSpawnMode.USD)
    assert cup.grasp_z_offset == pytest.approx(REFERENCE_CUP_HEIGHT + GRASP_HAND_CLEARANCE)


def test_the_task_ships_the_object_its_grasp_was_designed_for():
    """The cube, and what puts it there: the task and every diagnostic tool name the same object.

    Both are procedural and need nothing in the asset cache, so this field costs no runnability — but it is the whole of
    which object the task puts on the table, and it was ``"proxy"`` while every diagnostic tool defaulted to ``"cube"``.
    A task and its measurements describing different objects is the failure this pins against, not a preference for one
    shape. **The placement score is not what decides it**: the paired sixteen-layout design reads **16/16** for the cube
    at its own height, **16/16** for the cylinder at its own, and **16/16** for the cylinder at the 55 mm the **2/16**
    this docstring used to quote was measured at — so the score separates neither object nor height on the shipped code.
    ``cup_spawn_mode="proxy"`` still restores the cylinder exactly.
    """
    cfg = MoveCupCfg()
    assert cfg.cup_spawn_mode == CupSpawnMode.CUBE
    assert cfg.grasp_z_offset == pytest.approx(0.5 * CUBE_SIDE + CUBE_GRASP_CLEARANCE)
    assert cfg.gripper_closed_q == pytest.approx(0.5 * CUBE_SIDE - GRASP_INTERFERENCE_SOLID)


def test_only_an_object_under_75_mm_can_be_top_grasped_about_its_own_mass():
    """The hand's own reach, derived: why the 90 mm cylinder falls out of a top grasp and the 60 mm cube does not.

    The pads' face is 36.17-53.73 mm below the tool point and the palm's lowest vertex only 7.57 mm below it, both
    measured. Putting the face's *midpoint* on the object's centre of mass therefore leaves the palm 37.38 mm above it,
    and that is the whole half-height the object may have: **74.76 mm**. Reported from watching a video — *both spin and
    try to fall, only the cylinder falls, maybe because of its height* — and the height is exactly it.

    The bound is the *centred* one. The face's lowest edge reaches 53.73 mm below the tool point, so the cylinder is
    inside the tangent bound (92.3 mm) — which is why the honest statement is not "impossible" but "no useful window":
    at the lowest height its palm allows, the patch reaches 1.16 mm below its centre of mass with zero palm clearance.
    """
    from hardware.robots.franka import (
        FRANKA_PALM_LOWEST_BELOW_TOOL,
        top_grasp_max_straddling_height,
        top_grasp_palm_clearance,
        top_grasp_patch,
    )

    bound = top_grasp_max_straddling_height()
    assert bound == pytest.approx(0.07476, abs=5e-5)
    assert bound > CUBE_SIDE, "the shipped object must fit inside the hand's own reach"
    assert bound < CUP_HEIGHT, "the proxy cylinder must not, or this test is not about either object"

    # The cube's shipped grasp puts the window's lower edge on its own middle, so the whole of it is above the mass the
    # cube hangs from. The cylinder's *clearance* height — the one this project derived first — sits wholly above its
    # mass with only 1.27 mm of restoring lever and 2.43 mm of palm clearance, which is the worst of both regimes and
    # scored 1/8 over the eight pinned layouts it was chosen on; on the shipped 16-layout design the two tie at 16/16.
    cube_low, cube_high = top_grasp_patch(_cfg(CupSpawnMode.CUBE).grasp_z_offset)
    assert cube_low == pytest.approx(0.0), "the cube's window's lower edge is on its own middle"
    assert cube_high > 0.0, "and the loaded face is the half above it"
    assert top_grasp_palm_clearance(_cfg(CupSpawnMode.CUBE).grasp_z_offset, 0.5 * CUBE_SIDE) > 0.010

    clearance_tool = cup_origin_to_top(CupSpawnMode.PROXY) + GRASP_HAND_CLEARANCE
    assert clearance_tool == pytest.approx(0.055)
    proxy_low, _ = top_grasp_patch(clearance_tool)
    assert proxy_low > 0.0, "the clearance height puts the cylinder's patch entirely above its centre of mass"
    assert top_grasp_palm_clearance(clearance_tool, 0.5 * CUP_HEIGHT) == pytest.approx(0.00243, abs=5e-5)
    assert proxy_low == pytest.approx(0.00127, abs=5e-5), "1.27 mm of restoring lever is what the clearance leaves"

    # The height the task now derives puts the whole pad face on the object's top instead: 27.4 mm of lever and 28.6 mm
    # of palm clearance — measured 4/8 against the clearance height's 1/8 on the eight pinned layouts it was chosen on,
    # and 16/16 against the same 16/16 on the shipped paired design, which is why the geometry and not the rate carries.
    derived = _cfg(CupSpawnMode.PROXY).grasp_z_offset
    assert top_grasp_patch(derived)[0] == pytest.approx(0.02744, abs=5e-5)
    assert top_grasp_palm_clearance(derived, 0.5 * CUP_HEIGHT) == pytest.approx(0.0286, abs=5e-5)

    # `CUBE_GRASP_CLEARANCE` is the cube's own reading of the window and not a height the cylinder can use: on a 90 mm
    # cylinder the same rule puts the window's lower edge on its mass with only 1.16 mm of palm clearance — which is the
    # floor below, reached from the other side, and the reason the cylinder's own height comes from the top bite instead.
    cube_tool = _cfg(CupSpawnMode.CUBE).grasp_z_offset
    assert top_grasp_patch(cube_tool) == pytest.approx((cube_low, cube_high))
    assert top_grasp_palm_clearance(cube_tool, 0.5 * CUP_HEIGHT) == pytest.approx(0.00116, abs=5e-5)

    # And the lowest height the palm allows only just reaches the cylinder's centre of mass.
    floor = 0.5 * CUP_HEIGHT + FRANKA_PALM_LOWEST_BELOW_TOOL
    assert floor == pytest.approx(0.05257, abs=5e-5)
    assert top_grasp_patch(floor)[0] == pytest.approx(-0.00116, abs=5e-5)
