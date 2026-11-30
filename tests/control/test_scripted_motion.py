"""The scripted cycle as its own docstring states it, and the reference it moves along.

The profile cases are the arithmetic the cycle's speed comes from: a trapezoid that leaves and arrives at rest, an IK
clamp that may not outrun it, the travel a move is sized to, and the control period every one of those is expressed in.
They read no scene, so they sit apart from the waypoint cases the cycle is aimed with.
"""

from __future__ import annotations

import pytest
import torch

from _controllers_scene import _FakeEnv


# ---------------------------------------------------------------------------- scripted grasp


def test_pick_place_script_announces_what_it_does_and_what_is_marginal():
    """The grasp script works, and what is fragile about it must stay in the code, not only in a design doc.

    The warning has to name what was *fixed* and what *remains*, because the failure moved three times: first the arm
    was not weightless (`disable_gravity` is ignored on the Newton path), then the servo lag outran the reference, and
    what is left is the grip rather than the cycle. A warning that still blamed the Jacobian or the actuator would send
    the next reader down a settled path, and one that said the cycle fails would contradict the recorded runs.
    """
    import control.scripted as scripted

    doc = scripted.PickPlaceScriptedController.__doc__ or ""
    assert "grasps" in doc
    assert "robot_high_pd" in doc, "the warning should name the setting that fixes which arm the task runs"
    assert "gravcomp" in doc, "the warning should name the mechanism that actually removed the weight"
    assert "servo_lead_factor" in doc, "the warning should name the fix for the servo lag"
    assert "axis_alignment_error" in doc, "the warning should name the fix for the uncontrolled wrist"
    assert "success=True" in doc, "the warning should state what the cycle does now, with the measurement behind it"
    assert "10 mm per side" in doc, "the remaining margin must name the clearance budget, not just 'it is marginal'"


def test_pick_place_reference_interpolates_and_lands_on_the_goal():
    """The moving reference must start where the tool is and end on the goal, never past it.

    The interpolation follows a trapezoidal **speed** profile rather than a straight line in position. A linear ramp
    reaches full speed after a single step and stops dead at the goal, so every phase boundary was a step change in
    velocity — 0 to 0.36 m/s in one tick — and the lift-to-move boundary is a 90 degree corner at that speed. Measured
    on the shipped top-down grasp, the cup slid 38-70 mm down the grip during the carry and fell. What has to hold now
    is that the profile starts and ends at rest, lands exactly on the goal, never passes it, and never asks for more
    acceleration than :data:`REFERENCE_ACCEL`.
    """
    from control.scripted import MIN_TRAVEL_STEPS, PHASES, REFERENCE_ACCEL, REFERENCE_STEP, PickPlaceScriptedController

    approach = next(phase for phase in PHASES if phase.name == "approach")
    env = _FakeEnv(num_envs=3)
    controller = PickPlaceScriptedController()
    start = torch.tensor([[0.0, 0.0, 0.50]]).repeat(3, 1)
    controller._enter_phase(approach, env, start)
    goal = controller._phase_goal.clone()
    distance = float((goal - start).norm(dim=-1).max())
    assert controller._travel_steps >= MIN_TRAVEL_STEPS

    speeds: list[float] = []
    previous = start
    for steps in range(controller._travel_steps + 3):
        controller._phase_steps = steps
        reference = controller._reference(approach)
        reached = float((reference - start).norm(dim=-1).max())
        assert reached <= distance + 1e-9, "the reference passed the goal"
        speeds.append(float((reference - previous).norm(dim=-1).max()))
        previous = reference

    assert speeds[0] <= REFERENCE_ACCEL + 1e-9, "the profile must leave the start from rest"
    assert speeds[controller._travel_steps - 1] <= REFERENCE_ACCEL + 1e-9, "and arrive at rest"
    # Float32 rounding on the reference tensor, not slack in the design: the profile's arithmetic is exact in float64.
    assert max(speeds) <= REFERENCE_STEP + 1e-6, "the cruise speed is still the cap"
    steps_between = [abs(after - before) for before, after in zip(speeds, speeds[1:])]
    assert max(steps_between) <= REFERENCE_ACCEL * 1.01, (
        "the profile demanded more than its acceleration limit, which is the corner that threw the cup"
    )

    controller._phase_steps = controller._travel_steps
    torch.testing.assert_close(controller._reference(approach), goal)


def test_the_speed_profile_is_trapezoidal_and_bounded():
    """The pure profile: rest at both ends, a cruise only when the distance affords one, exact arrival."""
    from control.scripted import REFERENCE_ACCEL, REFERENCE_STEP, trapezoid_fraction

    def speeds(distance: float) -> tuple[list[float], int]:
        _, total = trapezoid_fraction(1, distance, REFERENCE_STEP, REFERENCE_ACCEL)
        fractions = [trapezoid_fraction(step, distance, REFERENCE_STEP, REFERENCE_ACCEL)[0] for step in range(total + 1)]
        return [abs(b - a) * distance for a, b in zip(fractions, fractions[1:])], total

    long_move, long_steps = speeds(0.40)
    assert max(long_move) == pytest.approx(REFERENCE_STEP, rel=1e-3), "a long move has to reach the cruise speed"
    assert long_steps > 40, "40 cm at 0.36 m/s takes at least 33 steps plus two ramps"

    short_move, short_steps = speeds(0.02)
    peak = max(short_move)
    assert 0.0 < peak < REFERENCE_STEP, "a move too short to reach the cruise becomes a triangle, not an exception"
    assert short_steps < long_steps

    for speeds_list in (long_move, short_move):
        assert speeds_list[0] > 0.0
        assert speeds_list[0] <= REFERENCE_ACCEL * 1.001
        assert max(speeds_list) <= REFERENCE_STEP + 1e-12
        deltas = [abs(b - a) for a, b in zip(speeds_list, speeds_list[1:])]
        assert max(deltas) <= REFERENCE_ACCEL * 1.001

    fraction, total = trapezoid_fraction(total_steps := 10_000, 0.25, REFERENCE_STEP, REFERENCE_ACCEL)
    assert fraction == 1.0, "the profile has to be exactly finished, or the phase never reaches its tolerance"


def test_a_zero_length_move_is_not_a_division_by_zero():
    """``orient`` targets the tool's *current* pose, so its distance is zero and its profile has to be a no-op."""
    from control.scripted import REFERENCE_ACCEL, REFERENCE_STEP, trapezoid_fraction

    fraction, total = trapezoid_fraction(1, 0.0, REFERENCE_STEP, REFERENCE_ACCEL)
    assert fraction == 1.0
    assert total == 1


def test_the_ik_clamp_is_written_as_the_tool_speed_it_produces():
    """Regression: the clamp is scaled by ``gain``, so its literal value is *not* the tool's speed.

    The clamp was set to 0.010 m when the gain was 1.0. The gain was later halved for stability and nothing else
    changed, so the arm's real speed silently became **5 mm per step** — half of what the constant said, and less than
    half of the reference's. Measured, the reference finished a side approach in 58 steps while the tool needed 130, so
    the 86-step budget cut the phase off 223 mm short. Two constants that have to agree are one expression now, and
    what is asserted is the two properties the design actually depends on: the speed the clamp produces, and that the
    arm cannot outrun its own reference.
    """
    from control.scripted import IK_GAIN, IK_KWARGS, REFERENCE_STEP, TOOL_STEP

    assert IK_KWARGS["gain"] == pytest.approx(IK_GAIN)
    assert IK_GAIN * IK_KWARGS["max_tool_step"] == pytest.approx(TOOL_STEP)
    assert TOOL_STEP < REFERENCE_STEP, "an arm that can outrun its reference overshoots the target and reaches the table"


def test_pick_place_travel_is_sized_to_the_reference_speed():
    """A long move must get more travel steps than a short one, and never a single-step jump.

    The phase is selected **by name**, not by index. `PHASES[0]` used to be ``approach``; a side grasp needs an
    ``orient`` phase in front of it, and an index-based test then silently started asserting about a phase whose target
    is the tool's *current* position — a zero-length move, so both cases came out at the minimum. The property under
    test is about a travelling phase, so it should say which one.
    """
    from control.scripted import MIN_TRAVEL_STEPS, PHASES, PickPlaceScriptedController

    approach = next(phase for phase in PHASES if phase.name == "approach")
    env = _FakeEnv(num_envs=3)
    near = PickPlaceScriptedController()
    near._enter_phase(approach, env, torch.tensor([[0.60, 0.0, 0.25]]).repeat(3, 1))
    far = PickPlaceScriptedController()
    far._enter_phase(approach, env, torch.tensor([[0.0, 0.0, 0.9]]).repeat(3, 1))

    assert far._travel_steps > near._travel_steps
    assert near._travel_steps >= MIN_TRAVEL_STEPS


def test_the_control_period_is_read_from_the_environment_and_not_from_a_constant():
    """The period every per-control-step quantity here is expressed in, from **one** definition.

    A diagnostic reads it for the same reason and is the reason it is public: ``tools/diag_robot_plant.py`` for the servo
    lead. A hard-coded 1/30 in it is correct for exactly as long as nothing moves the rate, and wrong by the ratio of
    the two periods afterwards while looking entirely reasonable — the same class of error as the diagnostic that
    measured a physics path the task does not use. ``step_dt`` wins when the environment publishes it, because that is
    the environment's own answer rather than a reconstruction of it.
    """
    from types import SimpleNamespace

    from control.scripted import control_dt

    config = SimpleNamespace(sim=SimpleNamespace(dt=1.0 / 600.0), decimation=20)
    assert control_dt(SimpleNamespace(cfg=config)) == pytest.approx(1.0 / 30.0), (
        "the shipped configuration's control period"
    )
    assert control_dt(SimpleNamespace(step_dt=1.0 / 120.0, cfg=config)) == pytest.approx(1.0 / 120.0), (
        "an environment that publishes its own step is not asked to have it reconstructed from the rates"
    )
