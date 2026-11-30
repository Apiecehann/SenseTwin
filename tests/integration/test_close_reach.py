"""Where the close meets an object, with a pad on each jaw — the arithmetic that decides a narrow object's fate.

A pad's contact face stands off its jaw, so a jaw commanded to a width ``q`` puts that face at ``q - standoff``, and the
close's ramp therefore meets an object of half-width ``R`` at a *jaw* of ``R + standoff``. The ramp's own gate is
``closed + press + margin``, and because the closed endpoint is ``R - press`` (the object's surface, less the press it is
commanded through) the gate is **``R + margin`` in the object's terms whatever the press is** — which is why sweeping the
press does not move when the pads arrive, only how far past the surface they are eventually driven.

The two rates are the cycle's own: the ramp gives up 0.5 mm of width per control step while it is clear, and 0.05 mm
once it is within that margin of the object, because that is where the force has to be resolved
(:data:`control.scripted.GRIPPER_APPROACH_STEP`, :data:`~control.scripted.GRIPPER_PRESS_STEP`). So a narrow object is met
*late* **by the ramp**: a 25 mm object at 60 of the ramp's 100 steps, the 60 mm benchmark cube at 25 of its 65. Both then
have the same 40 steps of press available — 2 mm at 0.05 mm per step.

**The pads meet it earlier than that, and that is what a narrow object's cycle ends of.** A particle contacts a shape
from its own radius plus the pipeline's margin, so a pad's surface reaches ``radius + margin`` **past** the face the
standoff is stated at, and the object is met that much sooner: the arithmetic is :func:`pads_reach_steps`, and the
measurement is `tests/integration/test_tactile_pad_narrow.py`'s narrow case. What a narrow object runs short of is therefore
neither the press nor the ramp's travel but a coupled solve that survives the contact.
"""

from __future__ import annotations

import math

import pytest

__all__ = ["close_contact_steps", "close_ramp_steps"]

OPEN_WIDTH = 0.04
"""The gripper's open endpoint [m], ``hardware.robots.franka.FRANKA_GRIPPER_OPEN_Q``: where every close starts."""

STANDOFF = 0.0069253
"""How far a pad's contact face stands inside its jaw [m], the shipped pair's own (`tasks.move_cup.cfg.pad_standoff`)."""

NARROW_MODES = ("die", "bar", "rod")
"""The modes whose object is 25 mm across the closing axis [-]: three shapes, one half-width."""


def _pads():
    """Returns the pair of sensor entries the tactile sheets declare: one pad per jaw, mirrored."""
    from hardware.sensors.kinds import SensorCfg

    quarter = 0.7071067811865476
    return tuple(
        SensorCfg(
            name=name,
            kind="tactile",
            bind=finger,
            pad="franka_pad_lattice",
            pos=(0.0, side * STANDOFF, 0.027),
            rot=(side * quarter, 0.0, 0.0, quarter),
        )
        for name, finger, side in (
            ("pad_left", "panda_leftfinger", -1.0),
            ("pad_right", "panda_rightfinger", 1.0),
        )
    )


def _padded(mode: str):
    """Returns the play config for one mode, with the shipped pair of pads on its jaws."""
    from tasks.move_cup.cfg import MoveCupPlayCfg

    base = MoveCupPlayCfg()
    return MoveCupPlayCfg(cup_spawn_mode=mode, sensors=type(base.sensors)(entries=(*base.sensors.entries, *_pads())))


def close_ramp_steps(mode: str) -> tuple[int, int]:
    """Returns one object's ``(steps to the contact, steps of ramp)`` at the shipped pacing [-].

    The contact is the gate plus the margin the crawl spends reaching the surface: the ramp travels to the gate at the
    free rate, and the last millimetre — the margin the gate is stated with — at the crawl's rate.
    """
    from control.scripted import GRIPPER_APPROACH_STEP, GRIPPER_CRAWL_MARGIN, GRIPPER_PRESS_STEP, close_steps_needed
    from tasks.move_cup.cfg import cup_grasp_interference

    cfg = _padded(mode)
    gate = cfg.gripper_closed_q + cfg.grasp_press + GRIPPER_CRAWL_MARGIN
    free = math.ceil(max(0.0, OPEN_WIDTH - gate) / GRIPPER_APPROACH_STEP)
    crawl = math.ceil(GRIPPER_CRAWL_MARGIN / GRIPPER_PRESS_STEP)
    return free + crawl, close_steps_needed(OPEN_WIDTH, cfg.gripper_closed_q, cfg.grasp_press)


def close_contact_steps(mode: str) -> int:
    """Returns the control steps into the close's ramp at which its pads meet that mode's object [-]; see :func:`close_ramp_steps`."""
    return close_ramp_steps(mode)[0]


def pads_reach_steps(mode: str) -> int:
    """Returns the control steps into the ramp at which the pads' own **surface** meets that mode's object [-].

    The number :func:`close_contact_steps` is not: a pad's ray grid is cast at the coat's *vertices*, and a vertex is a
    particle with a contact radius, so the surface a pad can touch an object with is its own face plus
    ``radius + soft_contact_margin``. Both are the gel's own constants and neither is a tuning knob:
    ``GEL_PARTICLE_RADIUS`` is half a millimetre (a fifth of the gel's thickness) and ``PAD_SOFT_CONTACT_MARGIN`` is a
    quarter of *it*, chosen so that a contact does not begin on overlap.

    The reach is therefore ``radius + margin`` of extra travel, spent at the crawl's rate because the gate is already
    open by then: on this pair that is **0.75 mm**, **fifteen** control steps earlier than the ramp's own contact.
    """
    from control.scripted import GRIPPER_PRESS_STEP
    from deps.newton_pad import PAD_SOFT_CONTACT_MARGIN
    from hardware.sensors.gel import GEL_PARTICLE_RADIUS

    reach = GEL_PARTICLE_RADIUS + PAD_SOFT_CONTACT_MARGIN
    return close_contact_steps(mode) - math.ceil(reach / GRIPPER_PRESS_STEP)


def test_a_pads_own_surface_reaches_past_the_face_its_standoff_is_stated_at():
    """The gel meets a narrow object about twenty control steps before the ramp does, and that is the whole difference.

    Measured against the scene (`tests/integration/test_tactile_pad_narrow.py`'s narrow case), the pads' first particle contact
    with a **25 mm** object is at control step **136-140** and the press reaches **0.13-0.33 mm** before the coupled solve
    leaves the representable range six to twelve steps later. The arithmetic here is what puts them there: **0.75 mm** of
    reach at **0.05 mm** a step is **fifteen** steps, so the pads' surface meets the object fifteen steps before the ramp's
    own contact step — which is the difference between a picture of the object and a picture of the gel, and is why the
    earlier reading of this cycle called a 25 mm object unmet.
    """
    from control.scripted import GRIPPER_PRESS_STEP
    from deps.newton_pad import PAD_SOFT_CONTACT_MARGIN
    from hardware.sensors.gel import GEL_PARTICLE_RADIUS

    reach = GEL_PARTICLE_RADIUS + PAD_SOFT_CONTACT_MARGIN
    assert reach == pytest.approx(0.00075), "the gel's own contact reach [m], and neither number is a knob here"
    assert math.ceil(reach / GRIPPER_PRESS_STEP) == 15, "the crawl's steps to spend it"

    for mode in ("cube", *NARROW_MODES):
        contact = close_contact_steps(mode)
        reached = pads_reach_steps(mode)
        assert reached == contact - 15, f"{mode}: the pads' surface meets the object 15 steps before their faces do"
        assert reached > 0

    assert pads_reach_steps("bar") == 45, "a 25 mm object is met 45 steps into the ramp, not 60"
    assert close_contact_steps("cube") - pads_reach_steps("cube") == 15, "and the cube's own gap is the same 15 steps"


def test_the_close_meets_every_object_where_the_pads_stand_off_its_jaws():
    """The gate is the object's own surface plus one margin, whatever press the task commands.

    The press cancels out of ``gate``: a wider press closes the endpoint by the same amount it widens the gate, so a run
    that sweeps the press moves *how far* the pads are driven past the surface and not *when* they arrive. That is the
    arithmetic behind the swept measurement in `docs/04-hardware` §14.4, whose four knobs (press, stiffness, substeps,
    and the pads moved off the jaws) left the step the episode ended on where it was.
    """
    from control.scripted import GRIPPER_CRAWL_MARGIN
    from tasks.move_cup.cfg import cup_contact_radius, cup_grasp_interference, cup_grasp_width

    for mode in ("cube", *NARROW_MODES):
        cfg = _padded(mode)
        radius = cup_contact_radius(mode)
        assert cfg.gripper_closed_q == pytest.approx(cup_grasp_width(mode) + STANDOFF), "the endpoint is the width, plus the pads"
        assert cfg.grasp_press == pytest.approx(cup_grasp_interference(mode))
        # In the object's own terms the gate is its surface plus the margin, for every press.
        assert cfg.gripper_closed_q + cfg.grasp_press + GRIPPER_CRAWL_MARGIN - STANDOFF == pytest.approx(
            radius + GRIPPER_CRAWL_MARGIN
        ), f"{mode}: the crawl does not begin at the object's own surface"


def test_a_25_mm_object_is_met_past_the_middle_of_the_close_and_the_cube_is_not():
    """Where a narrow object's contact lands, against the same ramp for the benchmark's 60 mm cube.

    Every mode has the same press available once its pads arrive — ``press / GRIPPER_PRESS_STEP`` = **40** control steps,
    the 2 mm of interference at 0.05 mm a step — so what a narrow object runs short of is *time*: its contact is 60 steps
    into a ramp of 100, where the cube's is 25 into 65.
    """
    from control.scripted import GRIPPER_PRESS_STEP
    from tasks.move_cup.cfg import cup_grasp_interference

    cube_contact, cube_ramp = close_ramp_steps("cube")
    assert (cube_contact, cube_ramp) == (25, 65), "the benchmark's own contact, at the shipped pacing"

    for mode in NARROW_MODES:
        contact, ramp = close_ramp_steps(mode)
        assert (contact, ramp) == (60, 100), f"{mode}: 25 mm is 25 mm and its ramp is the same one"
        assert contact > ramp / 2, "a narrow object is met past the middle of the close"
        assert ramp - contact == cube_ramp - cube_contact, (
            f"{mode}: the press left after the contact is the same for every mode -- "
            f"{cup_grasp_interference(mode)} m at {GRIPPER_PRESS_STEP} m a step"
        )
