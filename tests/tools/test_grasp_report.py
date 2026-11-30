"""The outcome column states only what the tool knows, as pure logic.

``tools/diag_grasp.py`` labelled every cycle whose episode never ended ``no grasp``. On the cube at 600 Hz that was
false for five of the seven cycles it described: the cube was carried 258-326 mm, the same distance the *successful*
cycles carried it, and it was the final state that failed the task's predicate rather than the grasp. So the column
reported a placement failure as a grasping one, and the only way to notice was to read it against the ``carried``
column printed beside it.

The fix is not a better threshold — a distance at which a cycle "did grasp" would be a guess dressed as a measurement.
It is to have the label state the one fact the tool has: the episode never ended, so the object was not placed. What
separates "never picked it up" from "picked it up and did not place it" is the ``carried`` and ``lifted`` columns.

:func:`~tools.diag_grasp.report_distribution` is a function of a list of :class:`~tools.diag_grasp.Cycle` records, so
none of this needs a simulator.

**A second defect, found by the same round of measurements, is in the sampling and not the report.** `diag_grasp.py`
seeded torch once at the top and then took each cycle's layout from wherever the stream had got to — but the
environment draws from that stream on every episode end, so a run whose cycles terminate early samples a *different*
sequence from one whose cycles run long. Three 16-cycle runs of the same command shared a layout at cycle 0 and
nowhere else, which means every cross-run rate this tool printed compared different layout sets.
:func:`~tools.diag_grasp.cycle_seed` pins cycle ``i`` to its own seed so two runs are paired cycle by cycle.
"""

from __future__ import annotations

import contextlib
import io
import math

import pytest
import torch

from tools.diag_grasp import (
    Cycle,
    cycle_seed,
    hand_relative_slip,
    report_distribution,
    resolved_close_budget,
    tilt_degrees,
)


def _report(cycles: list[Cycle]) -> str:
    """Runs the distribution report and returns everything it printed.

    Args:
        cycles: The cycles to report.

    Returns:
        The captured stdout.
    """
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        report_distribution(cycles, None)
    return stream.getvalue()


def _row(text: str, index: int) -> str:
    """Returns the per-cycle table row for one cycle index.

    Args:
        text: The captured report.
        index: The cycle's index.

    Returns:
        The row, stripped.
    """
    return next(line for line in text.splitlines() if line.strip().startswith(f"{index} "))


def test_a_cycle_that_carried_the_object_is_not_reported_as_a_grasp_failure() -> None:
    """The measured case: 326.0 mm carried, no episode end.

    This is row 8 of the ``--repeat 16 --noise 0.030`` run that motivated the change. Its old label said the object was
    never grasped while the column next to it said the object had been moved 326 mm.
    """
    text = _report([Cycle(cups_carried=0.326, cup_lift=0.1344, start_xy=(0.5844, -0.0071))])
    row = _row(text, 0)
    assert "no grasp" not in row
    assert "unplaced" in row


def test_the_label_does_not_invent_a_distance_at_which_the_grasp_happened() -> None:
    """A cycle that moved the object 1 mm and one that moved it 326 mm get the same label.

    Both episodes never ended, which is the entire fact the label is allowed to carry. A threshold here would be a
    guess, and the two columns that actually distinguish the cases are already printed.
    """
    text = _report([Cycle(cups_carried=0.001), Cycle(cups_carried=0.326)])
    assert "unplaced" in _row(text, 0)
    assert "unplaced" in _row(text, 1)
    assert "no grasp" not in text


def test_an_episode_that_ended_without_succeeding_is_dropped() -> None:
    """The other way to fail: the episode *did* end, which is its own outcome.

    Row 15 of the same run ended at step 287 with the cube carried 271.4 mm — the object left the workspace, so the
    environment terminated and reset. That is a different thing from an episode that simply never ended.
    """
    text = _report([Cycle(ended_at=287, success=False, cups_carried=0.2714)])
    row = _row(text, 0)
    assert "dropped" in row
    assert "unplaced" not in row


def test_a_success_is_labelled_a_success_not_a_quiet_version_of_a_failure() -> None:
    """The success branch is checked first, so a success is never reported by an outcome that describes a failure."""
    text = _report([Cycle(ended_at=261, success=True, cups_carried=0.2842)])
    row = _row(text, 0)
    assert "SUCCESS" in row
    assert "unplaced" not in row
    assert "dropped" not in row


def test_each_cycle_gets_its_own_reproducible_seed() -> None:
    """Cycle ``i`` must be the same layout in every run, and the cycles must still be different layouts from each other.

    Both halves matter. Identical seeds would make all 16 cycles the same layout — a sample of one, dressed as a
    sample of sixteen — and a seed that depends on anything but ``(seed, index)`` is what made the old sequence
    un-reproducible in the first place.
    """
    seeds = [cycle_seed(7, index) for index in range(16)]
    assert seeds == list(range(7, 23)), "the mapping is a pure function of the run seed and the cycle index"
    assert len(set(seeds)) == 16, "distinct cycles must draw distinct layouts"
    assert [cycle_seed(7, index) for index in range(16)] == seeds, "and it must not vary between calls"


def test_two_runs_of_the_same_command_pair_their_cycles() -> None:
    """The property the tool needs: run A's cycle 5 and run B's cycle 5 are the *same* layout.

    It is asserted through the seeds rather than through the simulator, because the layout is `torch`'s function of the
    seed and pinning the seed is the whole of what this tool controls. The environment's own resets consume the stream
    between cycles; re-seeding at the top of each cycle is what makes that consumption irrelevant.
    """
    assert [cycle_seed(7, index) for index in range(4)] == [cycle_seed(7, index) for index in range(4)]
    assert cycle_seed(7, 5) != cycle_seed(8, 5), "two different runs must still draw different layouts"


def _pose(qx: float = 0.0, qy: float = 0.0, qz: float = 0.0, qw: float = 1.0) -> torch.Tensor:
    """Returns a ``(7,)`` pose row at the origin with the given quaternion.

    Args:
        qx: Quaternion x.
        qy: Quaternion y.
        qz: Quaternion z.
        qw: Quaternion w.

    Returns:
        The pose row.
    """
    return torch.tensor([0.0, 0.0, 0.0, qx, qy, qz, qw], dtype=torch.float32)


def test_the_lean_is_the_angle_the_success_predicate_thresholds() -> None:
    """``tilt_degrees`` reads the same quantity the success predicate thresholds.

    The predicate thresholds ``success_upright_threshold`` (0.95) on ``1 - 2(qx^2 + qy^2)``, which *is* the rotation's
    ``(2, 2)`` element. Two readers of one number, so this pins the second against the first rather than against
    itself.
    """
    assert tilt_degrees(_pose()) == 0.0
    # A pure z rotation is a yaw: the body z stays vertical, so the lean is zero however large the angle is. This is
    # what makes a spin about the approach axis invisible to the predicate, which is deliberate — the jaws are
    # symmetric — and is why the lean is read *per phase* rather than as "did it rotate at all".
    for qz in (0.1, 0.5, 0.7071):
        assert tilt_degrees(_pose(qz=qz, qw=math.sqrt(max(0.0, 1.0 - qz * qz)))) == pytest.approx(0.0, abs=1e-4)

    # A 30 degree tilt about x: qx = sin(15deg).
    half = math.radians(30.0) / 2.0
    tilted = _pose(qx=math.sin(half), qw=math.cos(half))
    assert tilt_degrees(tilted) == pytest.approx(30.0, abs=1e-4)
    assert 1.0 - 2.0 * float(tilted[3]) ** 2 == pytest.approx(math.cos(math.radians(30.0)), abs=1e-6)

    # 90 degrees about y: the body z is horizontal, so the lean is a right angle — the state the task's 0.95
    # threshold (18.2 degrees) is nowhere near.
    assert tilt_degrees(_pose(qy=math.sin(math.radians(45.0)), qw=math.cos(math.radians(45.0)))) == pytest.approx(
        90.0, abs=1e-4
    )


def test_the_distribution_reports_the_close_pacing_beside_the_press() -> None:
    """The press column and the ramp column have to appear together, because neither attributes the other alone.

    Measured on the cube with the 60-step budget: the ramp ended 0.90 mm above the closed endpoint after using all 60
    steps, and the press was 0.09-1.00 mm of the commanded 2.00 mm. Printed alone, either number reads as a contact
    failure; together they say the close ran out of steps. The assertion is on the *presence* of both, because the
    numbers themselves are the simulator's and this module has no simulator.
    """
    cycles = [
        Cycle(
            touch_width=0.03062,
            close_width=0.03044,
            close_command=0.0289,
            close_endpoint=0.028,
            close_budget=60,
            close_steps=60,
            press_commanded=0.002,
            lift_first_tilt=0.8,
        ),
        Cycle(
            touch_width=0.03062,
            close_width=0.02990,
            close_command=0.0280,
            close_endpoint=0.028,
            close_budget=60,
            close_steps=42,
            press_commanded=0.002,
            lift_first_tilt=12.0,
        ),
    ]
    text = _report(cycles)
    assert "pacing" not in text, "the aggregate summary, not the single-cycle report"
    assert "press achieved" in text and "close ramp" in text
    assert "reached the closed endpoint in 1/2 cycles" in text, "the ramp's own endpoint is what is counted"
    assert "budget used at most 60 of 60 steps" in text
    assert "lean at liftoff" in text
    # The two rows carry the same numbers per cycle, so the aggregate cannot disagree with them: cycle 0's ramp is the
    # one that ended at 28.90 mm short of its endpoint and cycle 1's the one that reached it.
    first, second = _row(text, 0), _row(text, 1)
    assert "28.90" in first and "28.00" in second
    assert "+0.18" in first and "+0.72" in second, "the press each cycle achieved is printed beside its ramp"


def _xy(x: float, y: float) -> torch.Tensor:
    """Returns a ``(2,)`` world position.

    Args:
        x: World x [m].
        y: World y [m].

    Returns:
        The position.
    """
    return torch.tensor([x, y], dtype=torch.float32)


def test_the_slip_is_measured_against_the_hand_and_not_the_room() -> None:
    """A carried object and a slipped one must not read the same, and the tool's own motion is what separates them.

    The object's displacement from the room cannot answer "did the grip hold": the tool moves 150 mm up and hundreds
    of millimetres across during the same phases. Measured on the shipped cycle, the object is 5.2 mm from where the
    grip left it within four lift steps *while the tool's lateral motion over those steps is zero* — which is the case
    this pins, because it is the one where a room-frame measurement happens to agree and therefore looks right.
    """
    # The case that matters: the hand stays put and the object moves. A room-frame displacement would read the same,
    # which is exactly why the tool's term has to be there for the *other* case below.
    assert hand_relative_slip(_xy(0.005, 0.0), _xy(0.0, 0.0), _xy(0.0, 0.0), _xy(0.0, 0.0)) == pytest.approx(0.005)

    # The case that separates the two definitions: object and hand move together, so the grip held. The object has
    # still moved 0.30 m in the room, and a naive measurement would call that a 300 mm slip.
    moved = hand_relative_slip(_xy(0.30, 0.10), _xy(0.0, 0.0), _xy(0.30, 0.10), _xy(0.0, 0.0))
    assert moved == pytest.approx(0.0, abs=1e-9)

    # And a hand that moves *without* the object is a slip too, in the other direction — which is what the sign of the
    # subtraction is for.
    assert hand_relative_slip(_xy(0.0, 0.0), _xy(0.0, 0.0), _xy(0.01, 0.0), _xy(0.0, 0.0)) == pytest.approx(0.01)

    # The height is not part of it: the lift is meant to move the object up, so a vertical difference is the tool
    # lagging its own reference and not the object sliding in the grip.
    assert hand_relative_slip(_xy(0.0, 0.0), _xy(0.0, 0.0), _xy(0.0, 0.0), _xy(0.0, 0.0)) == 0.0


def test_the_distribution_reports_the_slip_beside_the_lean() -> None:
    """Both halves of "the lift did not hold it": how far the object moved in the grip, and how far it rotated.

    They are separate failures. An object can rotate to a diagonal and still be held at its centre (the pads follow it
    and the slack stays negative), and it can slip millimetres sideways without rotating at all. Reporting one without
    the other is how "the cube spins" and "the cube is not held" become the same sentence.
    """
    cycles = [
        Cycle(slip=0.0052, slip_lift=0.0050, tilt_lift_end=11.1, finger_close_end=0.0304, finger_lift_end=0.0297),
        Cycle(slip=0.0004, slip_lift=0.0004, tilt_lift_end=0.2, finger_close_end=0.0300, finger_lift_end=0.0300),
    ]
    text = _report(cycles)
    assert "slip in the grip" in text and "slip by liftoff" in text
    # The tool's other aggregates take the upper of the two middle values rather than averaging, so this pins that
    # convention here too — 5.2 and 0.4 mm report as 5.20, not 2.80.
    assert "median 5.20 mm" in text
    assert "fingers in lift" in text and "still closing in 1/2 cycles" in text


class _FakeGripperTerm:
    """The two endpoints a gripper action term exposes to the controller."""

    def __init__(self, open_width: float, closed_width: float) -> None:
        self.open_width = open_width
        self.closed_width = closed_width


class _FakeActionManager:
    """Resolves the one term :func:`resolved_close_budget` asks for."""

    def __init__(self, term: _FakeGripperTerm) -> None:
        self._term = term

    def get_term(self, name: str) -> _FakeGripperTerm:
        assert name == "gripper_action"
        return self._term


class _FakeCfg:
    """Only the published press is read."""

    def __init__(self, press: float) -> None:
        self.grasp_press = press


class _FakeEnv:
    """The two attributes :func:`resolved_close_budget` needs."""

    def __init__(self, open_width: float, closed_width: float, press: float) -> None:
        self.action_manager = _FakeActionManager(_FakeGripperTerm(open_width, closed_width))
        self.cfg = _FakeCfg(press)


def test_the_reported_budget_is_the_one_the_controller_will_resolve() -> None:
    """A header that contradicts the table under it is worse than no header.

    This tool printed ``close budget 60 steps`` while its own per-cycle rows said 78, because the header read the phase
    tuple the controller was *constructed* with and the controller resolves the budget later, in ``_ensure_ready``. The fix is
    to ask the controller — the same call the controller itself makes — rather than to restate the derivation here.
    """
    from control.scripted import PickPlaceScriptedController

    # The cube's own numbers: a 40 mm open width, a 28 mm endpoint and a 2 mm press -> 78 steps.
    cube = _FakeEnv(0.040, 0.028, 0.002)
    assert resolved_close_budget(cube, PickPlaceScriptedController()) == 78
    # And an explicit budget still wins over the derivation, which is what a sweep's control arm depends on.
    assert resolved_close_budget(cube, PickPlaceScriptedController(close_budget=60)) == 60
