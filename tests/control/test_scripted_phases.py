"""The phase plan as it ships, and what an environment may override in it.

`PHASES` and the profile applied to it are data, so a case can compare a candidate tuple against the shipped one field
by field; the environment's own answers for the lift and the carry are read from the config for the reason a sweep has
to share one scene.
"""

from __future__ import annotations

import torch

from _controllers_scene import _FakeEnv


def test_the_lift_profile_is_shipped_and_its_budget_covers_it():
    """The shipped lift is resolved into :data:`PHASES`, and its phase has room to finish the climb.

    Both halves are the same defect from two sides. The profile has to be *in* the shipped tuple rather than left for
    :func:`phases_for` to inject, or a close-budget sweep would look like it had also moved the lift — and the phase's
    step budget, which is a **floor** grown at phase entry, has to cover the profile it declares, or the lift ends on its
    budget instead of on its tolerance with the object still on the way up.
    """
    from control.scripted import (
        LIFT_ACCEL,
        LIFT_BUDGET_MARGIN,
        LIFT_HEIGHT,
        LIFT_SETTLE_STEPS,
        LIFT_SPEED,
        PHASES,
        LiftProfile,
        phases_for,
    )

    lift = next(phase for phase in PHASES if phase.name == "lift")
    assert (lift.settle_steps, lift.speed, lift.accel) == (LIFT_SETTLE_STEPS, LIFT_SPEED, LIFT_ACCEL)
    assert lift.max_steps >= LiftProfile().steps(LIFT_HEIGHT) + LIFT_BUDGET_MARGIN + 4, (
        "the shipped lift's own profile does not fit in its declared budget"
    )
    assert phases_for("top") == PHASES, "applying the shipped profile has to be a no-op"

    # A gentler cruise takes strictly longer over the same distance — which is why the budget is a floor rather than the
    # profile's own length: the profile a sweep swaps in is not the one the floor was sized for.
    gentle = LiftProfile(settle_steps=15, speed=0.003, accel=0.0001)
    assert gentle.steps(LIFT_HEIGHT) > LiftProfile().steps(LIFT_HEIGHT)

    lifted = phases_for("top", None, gentle)
    assert [phase.name for phase in lifted] == [phase.name for phase in PHASES]
    for before, after in zip(PHASES, lifted):
        if before.name != "lift":
            assert before == after, f"{before.name} moved with the lift's profile"
        else:
            assert (after.settle_steps, after.speed, after.accel) == (15, 0.003, 0.0001)
            assert after.max_steps == before.max_steps, "the declared budget is a floor the profile must not rewrite"


def test_the_step_bound_allows_for_a_phase_that_grows_its_own_budget():
    """``total_steps`` bounds the diagnostic loops, so it has to include what a profile can add to a declared budget."""
    from control.scripted import LIFT_BUDGET_MARGIN, LIFT_SPEED, PHASES, PickPlaceScriptedController

    controller = PickPlaceScriptedController()
    declared = sum(max(phase.max_steps, phase.hold_steps) for phase in PHASES)
    profiled = sum(1 for phase in PHASES if phase.speed is not None or phase.accel is not None)
    assert profiled == 1, "only the lift declares its own profile; this test's arithmetic assumes that"
    assert controller.total_steps == declared + LIFT_BUDGET_MARGIN + 4
    assert LIFT_SPEED < 0.012, "the shipped lift is deliberately slower than the cycle's own cruise"


def test_a_settle_phase_holds_its_entry_position_before_the_travel_starts():
    """The settle holds *where the phase entered*, and the travel is indexed from the step it ends on.

    Holding the entry position rather than the goal is the whole point: a settle is for *not moving*, so that a contact
    which has just been closed onto an object can be given the load it is about to carry before anything moves. An
    off-by-one here is not cosmetic — it silently spends one of the settle's steps as travel and starts the climb a step
    early, which is exactly the step the measurement says the load transfers on.
    """
    from control.scripted import LiftProfile, PickPlaceScriptedController, phases_for

    profile = LiftProfile(settle_steps=4, speed=0.006, accel=0.0005)
    lift = next(phase for phase in phases_for("top", None, profile) if phase.name == "lift")
    controller = PickPlaceScriptedController()
    start = torch.tensor([[0.60, 0.0, 0.25]])
    controller._phase_start = start.clone()
    controller._phase_goal = start + torch.tensor([[0.0, 0.0, 0.15]])
    controller._phase_distance = 0.15
    controller._phase_cruise = lift.speed
    controller._phase_accel = lift.accel

    for step in range(profile.settle_steps):
        controller._phase_steps = step
        torch.testing.assert_close(controller._reference(lift), start, msg=f"the settle moved on step {step}")

    controller._phase_steps = profile.settle_steps
    first = controller._reference(lift)
    assert float((first - start).norm()) > 0.0, "the travel has to start on the step after the settle"
    assert float((first - controller._phase_goal).norm()) > 0.0, "and start from rest, not at the goal"

    # The profile is offset by the settle, not stretched by it: it lands exactly on the goal on its own last step.
    total = profile.steps(controller._phase_distance)
    controller._phase_steps = profile.settle_steps + total - 1
    torch.testing.assert_close(controller._reference(lift), controller._phase_goal)


def test_the_environment_can_override_the_lift_profile():
    """The lift's motion is read from the environment's config, because a sweep has to share one physics scene.

    The reason is that the solver is not reproducible run to run, so a profile comparison needs several arms in one
    process and one scene, and a controller that fixed the profile at construction could not be swept at all.
    """
    from control.scripted import LIFT_SPEED, PickPlaceScriptedController

    env = _FakeEnv()
    assert PickPlaceScriptedController.lift_profile_for(env).speed == LIFT_SPEED, "an undeclared config keeps the module's"

    env.cfg.lift_settle_steps = 9
    env.cfg.lift_speed = 0.003
    env.cfg.lift_accel = 0.0002
    profile = PickPlaceScriptedController.lift_profile_for(env)
    assert (profile.settle_steps, profile.speed, profile.accel) == (9, 0.003, 0.0002)


def test_the_carry_profile_moves_only_the_phases_that_carry_the_object():
    """The traverse and the placement are paced together, and nothing else moves with them.

    They are a second seam rather than part of the lift's because the close hands the carry a symmetric 5.21 N grip with
    a 0.13 N imbalance, and over the carry one jaw falls to 0.18-1.93 N while the other climbs to 25.2 N, worst in the
    **move** phase in 6 cycles of 8 — clean over the lift alone is 6 of 8 and clean over the whole carry is **0 of 8**.
    The lift's own profile is what moved the wedge there, so the two have to be settable apart.
    """
    from control.scripted import CARRY_PHASES, CARRY_PROFILE, PHASES, LiftProfile, phases_for

    assert CARRY_PROFILE is None, "the task ships with the cycle's own pacing for the carry; a change is an arm of a sweep"
    assert CARRY_PHASES == ("move", "place")
    assert phases_for("top") == PHASES, "applying no carry profile has to be a no-op"

    paced = LiftProfile(settle_steps=2, speed=0.004, accel=0.0002)
    carried = phases_for("top", None, None, paced)
    assert [phase.name for phase in carried] == [phase.name for phase in PHASES]
    for before, after in zip(PHASES, carried):
        if before.name in CARRY_PHASES:
            assert (after.settle_steps, after.speed, after.accel) == (2, 0.004, 0.0002)
            assert after.max_steps == before.max_steps, "the declared budget is a floor the profile must not rewrite"
        else:
            assert before == after, f"{before.name} moved with the carry's profile"
            if before.name == "lift":
                assert before.speed is not None, "the lift keeps its own profile while the carry gets another"


def test_the_environment_can_declare_a_pacing_for_the_carry():
    """Declared pacing is read from the config, for the reason the lift's profile is: a sweep shares one scene."""
    from control.scripted import REFERENCE_ACCEL, REFERENCE_STEP, PickPlaceScriptedController

    env = _FakeEnv()
    assert PickPlaceScriptedController.carry_profile_for(env) is None, "an undeclared config asks for no carry pacing"

    env.cfg.carry_speed = 0.004
    env.cfg.carry_settle_steps = 3
    profile = PickPlaceScriptedController.carry_profile_for(env)
    assert profile is not None
    assert (profile.settle_steps, profile.speed, profile.accel) == (3, 0.004, REFERENCE_ACCEL), (
        "a declared speed with no declared acceleration keeps the cycle's own acceleration"
    )

    env.cfg.carry_accel = 0.0002
    env.cfg.carry_speed = None
    profile = PickPlaceScriptedController.carry_profile_for(env)
    assert profile is not None
    assert (profile.speed, profile.accel) == (REFERENCE_STEP, 0.0002)
