"""The close's two rates, and the budget its ramp needs to reach the object.

The ramp is arithmetic rather than taste: a coarse approach down to a distance gate and a crawl across the press, so
the cases here pin its two ends against the object's own surface and the step count the sum of them implies.
"""

from __future__ import annotations

import math

import pytest
import torch

from _controllers_scene import STEP_ABS, _FakeEnvWithGripper, _FakeGripperAction


# ---------------------------------------------------------------------------- the close's two rates


def _close_step(
    controller, env: _FakeEnvWithGripper, width: float, forces: list[float], *, fresh: bool = True
) -> float:
    """Runs one step of the close at ``width`` with ``forces`` reported, and returns the width given up [m].

    Compared by callers against a step length with ``abs=1e-7``: the width is a float32 tensor, so a 0.5 mm step comes
    back as 0.5000026 mm and a relative tolerance that tight would fail on the dtype rather than on the behaviour.

    Args:
        controller: The scripted controller under test.
        env: The fake environment holding the contact channels.
        width: Width to start the step from [m, per jaw].
        forces: The two jaw forces to report this step [N].
        fresh: Whether to clear the contact latch first. ``False`` carries a latch across steps, which is the whole point
            of the latch and therefore has to be expressible here — resetting it every call made the regression test
            pass vacuously against the unfixed code.
    """
    from control.scripted import PHASES

    close = next(phase for phase in PHASES if phase.name == "close")
    controller._gripper_width = torch.full((env.num_envs,), width, dtype=torch.float32)
    if fresh:
        controller._touched = torch.zeros((env.num_envs,), dtype=torch.bool)
    controller._grasped = torch.zeros((env.num_envs,), dtype=torch.bool)
    controller._grasp_steps = torch.zeros((env.num_envs,), dtype=torch.int32)
    env.forces = torch.tensor([forces], dtype=torch.float32)
    controller._gripper_channel(close, env)
    return width - float(controller._gripper_width[0])


def test_the_close_slows_before_it_touches_because_one_coarse_step_crosses_the_criterion():
    """The rate gate has to be a *distance*. Gated on force it crosses the criterion before it can react.

    Measured on the 60 mm cube, whose solid faces give the commanded interference nowhere to go: gated on the force, the
    pads loaded to **233 N and 173 N** — 15x :data:`~control.scripted.GRIPPER_GRASP_FORCE` — and the unbalanced part of
    that spun the 0.216 kg cube to **1328 deg/s** and threw it off the table. The reported symptom was that the cube
    *rolls for no reason*; the per-step trace put the first rotation on the step the jaws touched it, and none at all in
    the 117 steps before.

    So this pins the two ends of the ramp against the object's own surface, which sits exactly ``press`` short of the
    closed endpoint: far away the close is fast, and *at* the surface it is already slow.
    """
    from control.scripted import (
        GRIPPER_APPROACH_STEP,
        GRIPPER_CRAWL_MARGIN,
        GRIPPER_PRESS_STEP,
        PickPlaceScriptedController,
    )

    env = _FakeEnvWithGripper()
    controller = PickPlaceScriptedController()
    controller.gripper_action = _FakeGripperAction()
    closed, press = _FakeGripperAction.closed_width, env.cfg.grasp_press

    far = closed + press + GRIPPER_CRAWL_MARGIN + 10 * GRIPPER_APPROACH_STEP
    assert _close_step(controller, env, far, [0.0, 0.0]) == pytest.approx(GRIPPER_APPROACH_STEP, abs=STEP_ABS), (
        "free space stays fast"
    )

    surface = closed + press
    assert _close_step(controller, env, surface, [0.0, 0.0]) == pytest.approx(GRIPPER_PRESS_STEP, abs=STEP_ABS), (
        "the jaws reach the object's surface at the full coarse rate, so the contact is still made by a step worth tens "
        "of newtons and the close cannot stop on its force criterion"
    )

    # The gate cannot be *tighter* than one coarse step either, or the last fast step lands past the surface and the
    # crawl starts on the wrong side of the contact.
    assert GRIPPER_CRAWL_MARGIN >= GRIPPER_APPROACH_STEP


def test_the_close_does_not_return_to_the_fast_rate_when_the_force_drops_to_zero():
    """Regression: the reported force falls back to zero *while the pads are on the object*.

    The trace of the cube close reads ``(1.89, 5.83)``, then ``(0.00, 0.00)``, then ``(19.66, 0.81)``, then
    ``(0.00, 0.00)`` on four consecutive steps. With the contact test evaluated fresh every step, each of those zeros
    handed the close back to the 0.5 mm rate — ten times the press rate — *in the middle of the contact*, so the jaw was
    driven deeper exactly when the object was already loaded. That is a positive-feedback loop around the force that is
    supposed to stop the close, and it is the same chatter :data:`~control.scripted.GRIPPER_GRASP_STEPS` already debounces
    on the neighbouring branch; only one of the two was debounced.
    """
    from control.scripted import GRIPPER_CONTACT_FORCE, GRIPPER_PRESS_STEP, PickPlaceScriptedController

    env = _FakeEnvWithGripper()
    controller = PickPlaceScriptedController()
    controller.gripper_action = _FakeGripperAction()
    # Far from the endpoint, so the distance gate is *not* what this asserts about.
    far = _FakeGripperAction.closed_width + env.cfg.grasp_press + 0.010

    _close_step(controller, env, far, [GRIPPER_CONTACT_FORCE + 1.0, 0.0])
    assert bool(controller._touched[0]), "a jaw above the contact threshold has to latch"

    now = float(controller._gripper_width[0])
    assert _close_step(controller, env, now, [0.0, 0.0], fresh=False) == pytest.approx(
        GRIPPER_PRESS_STEP, abs=STEP_ABS
    ), "a zero-force step went back to the coarse rate while the pads were still on the object"


def test_the_close_budget_covers_the_ramp_its_own_two_rates_need():
    """The close's budget has to be at least the steps its two rates need to reach the endpoint they aim at.

    The ramp is arithmetic, not taste: ``GRIPPER_APPROACH_STEP`` across the free travel down to the crawl gate, then
    ``GRIPPER_PRESS_STEP`` across the gate width ``press + GRIPPER_CRAWL_MARGIN``. A budget below that sum does not
    shorten the ramp — it truncates it, and the close then ends on its budget with the commanded width still above the
    endpoint, so the object is held by whatever force the shortfall produces instead of by the close's own criterion.

    Measured on the cube with the 60-step budget this replaces: the ramp stopped **0.90 mm** above the endpoint
    (``cmd 28.90 mm`` against ``28.00`` — exactly the 18 missing steps at 0.05 mm each), the press reached 0.09-1.00 mm
    of the commanded 2.00 mm, the jaws reached 3.1-372.9 N against a 15 N criterion that fired in **0 of 16** cycles,
    and all sixteen went one-sided on the first step of the lift. The 78 here is that 60 + 18.
    """
    from control.scripted import CLOSE_BUDGET, GRIPPER_APPROACH_STEP, GRIPPER_CRAWL_MARGIN, GRIPPER_PRESS_STEP
    from control.scripted import close_steps_needed, resolve_close_budget

    # The free travel runs from the open width to the gate, and the gate is one press plus the margin above the
    # endpoint — the same expression the close itself gates on, which is what makes this the ramp's real length.
    open_width, closed_width, press = 0.040, 0.028, 0.002
    gate = closed_width + press + GRIPPER_CRAWL_MARGIN
    free_steps = math.ceil((open_width - gate) / GRIPPER_APPROACH_STEP)
    crawl_steps = math.ceil((gate - closed_width) / GRIPPER_PRESS_STEP)
    assert (free_steps, crawl_steps) == (18, 60), "the cube's ramp is 18 steps of travel plus 60 of crawl"
    assert close_steps_needed(open_width, closed_width, press) == free_steps + crawl_steps == 78
    assert resolve_close_budget(open_width, closed_width, press) == 78

    # A wider press needs more crawl, and the *floor* is what keeps a small object from getting a uselessly short close.
    # The proxy cylinder's own numbers: an open 40 mm, an endpoint of 26 mm and a 4 mm press, i.e. a gate at 31 mm, 18
    # steps of travel and 100 of crawl.
    assert resolve_close_budget(0.040, 0.026, 0.004) == 18 + 100 == 118
    assert resolve_close_budget(open_width, closed_width, 0.0) == CLOSE_BUDGET, "no press needs no crawl"
    assert close_steps_needed(0.040, 0.040, 0.002) == 60, "zero free travel still has to cross the gate"

    with pytest.raises(ValueError, match="rates must be positive"):
        close_steps_needed(0.040, 0.028, 0.002, press_step=0.0)


def test_the_controller_derives_its_close_budget_from_the_object_not_from_a_constant():
    """**The bug this round.** The close's budget was the literal :data:`CLOSE_BUDGET`, and on the cube that is 18 short.

    It is not a shortfall that announces itself: the close still runs, still touches the object, still loads both jaws.
    It simply ends on its *step budget* with the commanded width 0.90 mm above the endpoint, so the object is held by
    the ~3 N that press produces instead of the 15 N the criterion asks for — and then the first step of the lift,
    where the object is carried by one jaw, is where it starts to rotate. Measured on the cube at the shipped setting:
    the press reached 0.09-1.00 mm of the commanded 2.00 mm, the criterion fired in **0 of 16** cycles, and all sixteen
    went one-sided at liftoff.

    So the budget is a property of the object, like the grasp height and the grip width: the ramp's length is its two
    rates against its two distances, and the distances are ``open - (closed + press + margin)`` and ``press + margin``.
    """
    from control.scripted import CLOSE_BUDGET, PickPlaceScriptedController

    # The cube's own numbers: a 40 mm open width, a 28 mm endpoint and a 2 mm press -> 78 steps.
    cube = dict(open_width=0.040, closed_width=0.028, press=0.002)
    assert PickPlaceScriptedController().close_budget_for(**cube) == 78
    assert 78 > CLOSE_BUDGET, (
        "the derivation has to be doing something: if the constant already covered the cube's ramp there would be "
        "nothing to derive"
    )
    # The proxy cylinder presses twice as far into a solid object, so its ramp is longer — which is the point of
    # deriving rather than adding 18 to a constant.
    assert PickPlaceScriptedController().close_budget_for(open_width=0.040, closed_width=0.026, press=0.004) == 118
    # The reference cup's wall caps its press so tightly that the floor is what it gets.
    assert PickPlaceScriptedController().close_budget_for(
        open_width=0.040, closed_width=0.033217, press=0.000783
    ) == CLOSE_BUDGET

    # And an explicit budget overrides the derivation outright, in both directions.
    assert PickPlaceScriptedController(close_budget=60).close_budget_for(**cube) == 60
    assert PickPlaceScriptedController(close_budget=200).close_budget_for(**cube) == 200


def test_an_explicit_close_budget_is_used_exactly_and_not_floored():
    """A diagnostic that asks for a 60-step close has to get one, or a sweep's control arm is a different experiment.

    This is the reason the budget is not simply ``max(floor, needed)``: the floor is right for the *default*, and wrong
    for a caller that is deliberately reproducing a truncated close in order to measure it. The budget sweep over
    60/78/100/130/160 is exactly that caller, and if the controller raised 60 to 78 the control arm would silently become
    one of the treatments.
    """
    from control.scripted import PickPlaceScriptedController, phases_for

    def close_steps(phases) -> int:
        return next(phase.hold_steps for phase in phases if phase.name == "close")

    assert close_steps(phases_for("top", 40)) == 40, "explicit below the ramp's own length"
    assert close_steps(phases_for("top", None)) == 60, "None keeps the tuple's own"
    assert close_steps(phases_for("top", 60)) == 60
    assert close_steps(phases_for("side", 40)) == 40, "the side cycle's close takes it too"

    controller = PickPlaceScriptedController(close_budget=40)
    assert close_steps(controller.phases) == 40

    with pytest.raises(ValueError, match="close_budget must be positive"):
        phases_for("top", 0)
    with pytest.raises(ValueError, match="unknown approach"):
        phases_for("overhand", 40)


def test_replacing_the_close_budget_touches_nothing_else_in_the_cycle():
    """Only the close's ``hold_steps`` may move, and only on the close.

    The budget is a pacing change, so a phase that gained a different tolerance or target along with it would make a
    budget sweep unreadable — the comparison would carry a second, unstated change.
    """
    import dataclasses

    from control.scripted import PHASES, PickPlaceScriptedController, phases_for

    bumped = phases_for("top", 200)
    assert [phase.name for phase in bumped] == [phase.name for phase in PHASES]
    for before, after in zip(PHASES, bumped):
        if before.name == "close":
            assert after.hold_steps == 200
            assert dataclasses.replace(before, hold_steps=200) == after
        else:
            assert before == after, f"{before.name} moved with the close's budget"

    # And the cycle's own step bound follows it. `total_steps` takes the *larger* of a phase's two budgets, so the
    # close's 90-step `max_steps` is what bounds it until `hold_steps` passes 90 — which is why a 60-step budget and a
    # 78-step one give the same `total_steps`, and only the 200 does not.
    base = PickPlaceScriptedController(close_budget=60).total_steps
    assert PickPlaceScriptedController(close_budget=78).total_steps == base, "still inside the phase's own max_steps"
    assert PickPlaceScriptedController(close_budget=200).total_steps - base == 200 - 90
