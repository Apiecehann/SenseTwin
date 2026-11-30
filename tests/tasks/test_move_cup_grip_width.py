"""The grip the pads close to: the radius they reach and the press they stop at.

Everything here is derived from the object rather than carried as a constant --- the width follows the radius and the
reference cup's measured wall, and the one number is read by the channel, the grasp bonus, the success predicate and
the open-ratio observation alike. The heights those widths are taken at are `test_move_cup_mode_geometry.py` and the
objects themselves `test_move_cup_objects.py`.
"""

from __future__ import annotations

import pytest

from tasks.move_cup.assets import (
    CUP_RADIUS,
    REFERENCE_CUP_HEIGHT,
    REFERENCE_CUP_RIM_RADIUS,
    CupSpawnMode,
)
from tasks.move_cup.cfg import (
    GRIPPER_OPEN_Q,
    MoveCupCfg,
    cup_grasp_width,
)

from _move_cup_geometry_scene import MODES, _cfg


def test_the_grip_width_follows_the_objects_radius_and_its_wall():
    """The closed endpoint is ``radius - press``; the radius comes from the object, the press from its *wall*.

    For the solid proxy that is the nominal 4 mm. For the reference cup it is bounded: see
    :func:`test_the_press_never_reaches_the_cups_inner_wall`, which is the failure this test's second half guards.
    """
    from tasks.move_cup.assets import GRASP_INTERFERENCE
    from tasks.move_cup.cfg import cup_grasp_interference

    assert cup_grasp_width(CupSpawnMode.PROXY) == pytest.approx(CUP_RADIUS - GRASP_INTERFERENCE)
    assert cup_grasp_interference(CupSpawnMode.PROXY) == pytest.approx(GRASP_INTERFERENCE), (
        "a solid object has no inner surface, so its press is the nominal one"
    )
    assert cup_grasp_interference(CupSpawnMode.USD) < GRASP_INTERFERENCE, (
        "the reference cup is a shell, so its press is bounded by the wall"
    )
    assert cup_grasp_width(CupSpawnMode.USD) == pytest.approx(
        REFERENCE_CUP_RIM_RADIUS - cup_grasp_interference(CupSpawnMode.USD)
    )
    delta = cup_grasp_width(CupSpawnMode.USD) - cup_grasp_width(CupSpawnMode.PROXY)
    assert delta == pytest.approx(REFERENCE_CUP_RIM_RADIUS - CUP_RADIUS - (cup_grasp_interference(CupSpawnMode.USD) - GRASP_INTERFERENCE))
    assert delta != 0.0


def test_a_gel_pad_inside_the_jaws_widens_the_endpoint_by_its_own_standoff():
    """What a run with pads states instead, and the measurement that makes it necessary.

    A pad is a layer of gel *inside* the jaws, so a jaw commanded to a distance ``q`` puts its pad's contact face at
    ``q - standoff``: the endpoint that presses an object by the same amount is ``radius - press + standoff``. Left out,
    a run presses the cup by both pads' thickness — measured on the shipped pair, **13.85 mm**, which ends the episode on
    the close. A run with no pads adds zero, so the base task's measured grasp is untouched, and the width is read off
    the *pads the sheet declares* rather than off a constant here.
    """
    from hardware.sensors.kinds import SensorCfg
    from hardware.sensors.tactile import pad_spec
    from tasks.move_cup.cfg import MoveCupCfg, pad_standoff

    assert pad_standoff(()) == 0.0, "a run with no pad narrows nothing"
    assert MoveCupCfg().gripper_closed_q == pytest.approx(cup_grasp_width(CupSpawnMode.CUBE)), (
        "the base task's grip is its own: no pad, no standoff"
    )

    standoff = 0.0069253
    quarter = 0.7071067811865476
    entries = [
        SensorCfg(
            name=name,
            kind="tactile",
            bind=finger,
            pad="franka_pad_lattice",
            pos=(0.0, side * standoff, 0.027),
            rot=(side * quarter, 0.0, 0.0, quarter),
        )
        for name, finger, side in (("pad_left", "panda_leftfinger", -1.0), ("pad_right", "panda_rightfinger", 1.0))
    ]
    specs = tuple(pad_spec(entry) for entry in entries)
    measured = pad_standoff(specs)
    assert measured == pytest.approx(standoff, abs=1e-6), "the standoff is the gel's thickness plus its clearance"

    base = MoveCupCfg()
    from hardware.sensors.kinds import TACTILE_FIELDS  # noqa: F401 - the fields the entries above state

    padded = MoveCupCfg(sensors=type(base.sensors)(entries=(*base.sensors.entries, *entries)))
    assert padded.gripper_closed_q == pytest.approx(base.gripper_closed_q + measured)
    assert padded.actions.gripper_action.closed_expr["panda_finger.*"] == pytest.approx(padded.gripper_closed_q), (
        "every consumer of the grip width is stated from the same number"
    )
    assert padded.grasp_press == pytest.approx(base.grasp_press), "the press is the object's, and it did not move"
    assert base.grasp_closing_axis == "free", (
        "a run without pads keeps the free spin: a rigid finger meets an edge as well as a face, and the base task's "
        "measured grasp is the base task's"
    )
    assert padded.grasp_closing_axis == "object", (
        "a pad is a plate of elastomer and has to land *flat*: the closing axis follows the object's own face, which is "
        "what a free spin 4.4 degrees off it does not do"
    )
    assert MoveCupCfg(grasp_closing_axis="free", sensors=type(base.sensors)(entries=(*base.sensors.entries, *entries))).grasp_closing_axis == "free", (
        "and a sheet that states the axis itself is not overruled by the derivation"
    )


def test_the_press_never_reaches_the_cups_inner_wall():
    """**The bug this round.** The pads were commanded past the cup's *inner* surface, so they went through the wall.

    Measured from the mesh: the reference cup's outer wall is 34.00 mm at the rim and 30.59 mm at
    the 70 mm a side grasp closes at, while its inner surface is a frustum from 21.65 mm at the floor to **30.20 mm** at
    the rim. The nominal press is 4 mm, so the pad face was commanded to ``34.00 - 4.00 = 30.00 mm`` — **0.20 mm inside
    the inner surface**. Both pads were through a 3.8 mm wall, pushing on it from the inside, which is an outward force
    rather than a grip, and *which* pad broke through was decided by the cup's ~0.5-1 mm centring error.

    Measured consequence, and the reason this test exists: the close ended symmetric (both jaws 9-19 N) and then, during
    the lift, the loading went one-sided — 24-110 N on one jaw against 0.0-0.8 N on the other — the cup pivoted on the
    one pad still outside the wall and slipped out. A viewer reported it exactly: *the claw stuck into the cup, but the
    cup still slipped.*
    """
    from tasks.move_cup.assets import (
        GRASP_INTERFERENCE,
        GRASP_WALL_MARGIN,
        REFERENCE_CUP_LIP_INNER_RADIUS,
        reference_cup_inner_radius_at,
        reference_cup_wall_thickness_at,
    )
    from tasks.move_cup.cfg import cup_contact_height, cup_grasp_interference

    # The measurement itself: the wall is thinnest low down and thickest at the rim, and the inner surface is widest
    # there — so the rim is the binding height for a top-down grasp.
    assert reference_cup_inner_radius_at(REFERENCE_CUP_HEIGHT) == pytest.approx(REFERENCE_CUP_LIP_INNER_RADIUS)
    assert reference_cup_wall_thickness_at(REFERENCE_CUP_HEIGHT) == pytest.approx(0.0038, abs=1e-4)
    assert reference_cup_wall_thickness_at(0.070) == pytest.approx(0.00253, abs=1e-4)
    assert reference_cup_wall_thickness_at(0.0025) == pytest.approx(0.00186, abs=1e-4)
    assert reference_cup_wall_thickness_at(REFERENCE_CUP_HEIGHT) > reference_cup_wall_thickness_at(0.0025), (
        "the wall thickens upward; if that ever reverses the binding height moves"
    )

    for approach in ("top", "side"):
        height = cup_contact_height(CupSpawnMode.USD, approach)
        inner = reference_cup_inner_radius_at(height)
        width = cup_grasp_width(CupSpawnMode.USD, approach)
        assert width > inner, f"the {approach} grasp's pad face is inside the cup's cavity"
        assert width - inner >= GRASP_WALL_MARGIN - 1e-9, (
            f"the {approach} grasp keeps only {(width - inner) * 1000:.2f} mm from the inner wall, "
            f"less than the {GRASP_WALL_MARGIN * 1000:.1f} mm the cup's centring error needs"
        )
        assert cup_grasp_interference(CupSpawnMode.USD, approach) <= reference_cup_wall_thickness_at(height)

    # And this is what it was: the nominal press, applied unconditionally, reaches past the inner surface.
    assert REFERENCE_CUP_RIM_RADIUS - GRASP_INTERFERENCE < REFERENCE_CUP_LIP_INNER_RADIUS, (
        "the nominal 4 mm press no longer breaks through — if that is now false, the bound is doing nothing and this "
        "test has stopped asserting anything"
    )


def test_a_side_grasp_closes_on_the_wall_at_its_own_height_not_on_the_rim():
    """The two approaches do not contact the same radius, and using the wrong one silently removes the grip.

    A top-down grasp lands on the cup's **rim** — the widest thing in the pads' 63.6 mm vertical span — so the rim's
    34.0 mm is its contact radius at every height. A side grasp closes at the height it approaches at, where the outer
    wall is a cone: **30.59 mm** at the 70 mm this task uses. Commanding the rim's radius there leaves only 0.6 mm of
    interference instead of 4.0, which measured 2 N per jaw where the close criterion wants 15, and 8 of 12 episodes
    peaking at 1.3 N or less. The hand arrived correctly and did not press.

    A side grasp's wall is also thinner — 2.53 mm at 70 mm against 3.80 mm at the rim — so its press is bounded more
    tightly for the same reason. See :func:`test_the_press_never_reaches_the_cups_inner_wall`.
    """
    from tasks.move_cup.assets import REFERENCE_CUP_SIDE_GRASP_HEIGHT, reference_cup_radius_at
    from tasks.move_cup.cfg import cup_contact_radius, cup_grasp_interference

    height = REFERENCE_CUP_SIDE_GRASP_HEIGHT
    wall = reference_cup_radius_at(height)
    assert wall < REFERENCE_CUP_RIM_RADIUS, (
        "the side grasp height must sit below the lip, or there is no distinction to make"
    )
    assert cup_contact_radius(CupSpawnMode.USD, "side", height) == pytest.approx(wall)
    assert cup_grasp_width(CupSpawnMode.USD, "side", height) == pytest.approx(
        wall - cup_grasp_interference(CupSpawnMode.USD, "side", height)
    )
    assert cup_grasp_interference(CupSpawnMode.USD, "side", height) < cup_grasp_interference(CupSpawnMode.USD, "top"), (
        "the lower grasp has the thinner wall, so its press must be the smaller one"
    )
    assert cup_grasp_width(CupSpawnMode.USD, "top") - cup_grasp_width(CupSpawnMode.USD, "side", height) > 0.002, (
        "the two approaches still differ by millimetres of grip, which is the difference between pressing and not"
    )
    # A proxy cylinder has one radius at every height, so for it the approach cannot matter.
    assert cup_grasp_width(CupSpawnMode.PROXY, "side", height) == cup_grasp_width(CupSpawnMode.PROXY, "top")


def test_the_config_resolves_its_grip_from_its_own_approach():
    """A config that states a side approach must command a side grip: the two are set apart by two fields."""
    side = MoveCupCfg(cup_spawn_mode=CupSpawnMode.USD, grasp_approach="side")
    top = MoveCupCfg(cup_spawn_mode=CupSpawnMode.USD, grasp_approach="top")
    assert side.gripper_closed_q < top.gripper_closed_q
    assert side.gripper_closed_q == pytest.approx(
        cup_grasp_width(CupSpawnMode.USD, "side", side.side_grasp_height)
    )


def test_the_published_press_is_the_surface_distance_the_close_gates_on():
    """``grasp_press`` is published so the close knows *where the object is*, so it has to be the width's own term.

    The scripted close starts its slow crawl one press before the closed endpoint (see
    :data:`~control.scripted.GRIPPER_CRAWL_MARGIN`), which is only the object's surface if the press is the same number
    ``gripper_closed_q`` was derived from. A second, independently-written press would put the crawl somewhere else, and
    the failure is the quiet kind: the crawl still happens, just not across the contact, so the close still crosses its
    own force criterion in a single coarse step.
    """
    from tasks.move_cup.cfg import cup_contact_radius, cup_grasp_interference

    for mode in MODES:
        for approach in ("top", "side"):
            cfg = MoveCupCfg(cup_spawn_mode=mode, grasp_approach=approach)
            press = cup_grasp_interference(mode, approach, cfg.side_grasp_height)
            assert cfg.grasp_press == pytest.approx(press), f"{mode}/{approach}: press disagrees with the interference"
            assert cfg.gripper_closed_q == pytest.approx(
                cup_contact_radius(mode, approach, cfg.side_grasp_height) - cfg.grasp_press
            ), f"{mode}/{approach}: the closed endpoint is not the surface less the published press"


def test_the_grip_width_is_still_reachable_by_the_open_channel():
    """A closed endpoint above the open width would invert the channel and command the jaws the wrong way."""
    for mode in MODES:
        assert cup_grasp_width(mode) < GRIPPER_OPEN_Q


@pytest.mark.parametrize(
    "mode, grip_width",
    ((CupSpawnMode.PROXY, 0.026), (CupSpawnMode.USD, 0.0317)),
)
def test_every_consumer_of_the_grip_width_agrees(mode: CupSpawnMode, grip_width: float):
    """One number, four readers: the channel, the grasp bonus, the success predicate and the open-ratio observation.

    This is the test that would have caught the dead override. A field that only *some* readers see is worse than a
    wrong constant, because the sweep and the success predicate then disagree about what was commanded.
    """
    cfg = _cfg(mode)
    assert cfg.gripper_closed_q == pytest.approx(grip_width)
    assert next(iter(cfg.actions.gripper_action.closed_expr.values())) == pytest.approx(grip_width)
    assert cfg.rewards.grasp.params["closed_q"] == pytest.approx(grip_width)
    assert cfg.terminations.success.params["closed_q"] == pytest.approx(grip_width)
    assert cfg.observations.privileged.gripper_open_ratio.params["closed_q"] == pytest.approx(grip_width)


def test_resolving_the_width_does_not_leak_between_instances():
    """The MDP terms are class-level defaults, so a config that *mutates* a param dict rewrites every later config.

    Measured before the fix: building a reference-cup config and then a proxy config left the proxy's grasp bonus
    scoring against 0.030. Rebinding the dict is what makes the resolution local.
    """
    usd = _cfg(CupSpawnMode.USD)
    proxy = _cfg(CupSpawnMode.PROXY)
    assert proxy.rewards.grasp.params["closed_q"] == pytest.approx(0.026)
    assert usd.rewards.grasp.params["closed_q"] == pytest.approx(0.0317)
    assert proxy.rewards.grasp.params is not usd.rewards.grasp.params
    assert proxy.terminations.success.params is not usd.terminations.success.params
