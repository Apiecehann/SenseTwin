"""What the close reads to decide it has a grip, and where it aims the jaws to get one.

The criterion is resolved from the plant it runs against - the fingers' springs, or the pads' own depth - so the cases
pin the instrument and the threshold, the sign that separates a loaded jaw from a travelling one, and the object's own
face the closing axis is taken from.
"""

from __future__ import annotations

import math

import pytest
import torch

from _controllers_scene import STEP_ABS, _FakeEnvWithGripper, _FakeGripperAction


# ---------------------------------------------------------------------------- verifying the grip


class _FakeField:
    """One entry of an Isaac Lab data buffer, which the controller reads ``.torch`` off as it does the live proxy."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


class _FakeRobotData:
    """The robot buffers a controller resolves against: the two the grip criterion reads and the three it looks up.

    The Jacobian is only ever *shaped* here — ``_ensure_ready`` reads its body count to check the tool point's row
    mapping and nothing else — so it is zeros with the Panda's own width: nine joints, and ten body rows for a
    fixed-base arm whose root has no Jacobian row.
    """

    def __init__(self, positions: torch.Tensor, stiffness: torch.Tensor) -> None:
        self.joint_pos = _FakeField(positions)
        self.joint_stiffness = _FakeField(stiffness)
        self.joint_damping = _FakeField(torch.full_like(stiffness, 80.0))
        self.default_joint_pos = _FakeField(positions.clone())
        self.body_link_jacobian_w = _FakeField(torch.zeros((positions.shape[0], 10, 6, positions.shape[1])))


class _FakeRobot:
    """The articulation, with the two name lookups the tool point and the finger selection are built from.

    The names and indices are the real Panda's: joints ``0..6`` are the arm, ``7`` and ``8`` are the fingers, the finger
    *bodies* are 7 and 8, and ``panda_hand`` is 9. A fake that answered ``0`` and ``1`` would let the very indexing this
    is here to pin go wrong quietly.
    """

    ARM_NAMES = ("panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7")
    FINGER_NAMES = ("panda_leftfinger", "panda_rightfinger")
    HAND_NAME = "panda_hand"

    def __init__(self, positions: torch.Tensor, stiffness: torch.Tensor) -> None:
        self.data = _FakeRobotData(positions, stiffness)
        self.num_base_dofs = 0

    def find_joints(self, patterns: list[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Returns the arm's seven joints, in the order the pattern names them."""
        assert list(patterns) == ["panda_joint.*"], f"a controller asked for {patterns!r}"
        return list(range(7)), list(self.ARM_NAMES)

    def find_bodies(self, patterns: list[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Returns the two fingers or the hand, whichever was asked for."""
        names = list(patterns)
        if names == list(self.FINGER_NAMES):
            return [7, 8], names
        if names == [self.HAND_NAME]:
            return [9], names
        raise AssertionError(f"a controller asked for bodies {names!r}")


class _FakeFingerEnv(_FakeEnvWithGripper):
    """``_FakeEnvWithGripper`` plus the fingers and their springs, as the real environment publishes them.

    The buffers are nine joints wide with the fingers at 7 and 8, which is where they sit on the real Panda: a fake that
    put them at 0 and 1 would pass while the controller indexed the wrong columns.
    """

    FINGER_IDS = (7, 8)

    def __init__(
        self,
        num_envs: int = 1,
        *,
        positions: tuple[float, float] = (0.028, 0.028),
        stiffness: tuple[float, float] = (2000.0, 2000.0),
    ) -> None:
        super().__init__(num_envs)
        self.step_dt = 1.0 / 30.0
        self.finger_joint_ids = list(self.FINGER_IDS)
        width = max(self.FINGER_IDS) + 1
        joint_pos = torch.zeros((num_envs, width), dtype=torch.float32)
        # The arm's own gains are the Panda's 400/80 and not zero: `_ensure_ready` resolves the servo lead from them, and
        # a zero gain there is a division the lead factor's clamp cannot save.
        joint_stiffness = torch.zeros((num_envs, width), dtype=torch.float32)
        joint_stiffness[:, : min(self.FINGER_IDS)] = 400.0
        for column, (position, gain) in zip(self.FINGER_IDS, zip(positions, stiffness)):
            joint_pos[:, column] = position
            joint_stiffness[:, column] = gain
        self.scene["robot"] = _FakeRobot(joint_pos, joint_stiffness)


def _finger_controller(env: _FakeFingerEnv, width: float = 0.028):
    """Returns a controller armed with the finger buffers of ``env`` and a commanded width, ready for ``_jaw_load_of``.

    The buffers are sliced the way :meth:`PickPlaceScriptedController._ensure_ready` slices them, so the test exercises the
    real call shape rather than a friendlier one.

    Args:
        env: The fake environment holding the finger buffers.
        width: Width the controller has commanded [m, per jaw].

    Returns:
        The controller.
    """
    from control.scripted import PickPlaceScriptedController

    controller = PickPlaceScriptedController()
    controller._gripper_width = torch.full((env.num_envs,), width, dtype=torch.float32)
    controller._finger_joint_ids = tuple(env.finger_joint_ids)
    controller._finger_stiffness = env.scene["robot"].data.joint_stiffness.torch[:, list(env.finger_joint_ids)]
    return controller


def test_the_grip_criterion_is_a_fraction_of_what_the_press_can_deliver():
    """The threshold is derived from the two numbers that bound it, and 15 N was outside both.

    A finger drives a *position* through a known stiffness, so the most a jaw can be asked to carry is
    ``stiffness x press`` — 2000 N/m against the cube's 2 mm of interference is **4 N**, and the 15 N this replaces is
    therefore **7.5 mm** of deflection the close was never going to command. That is why the criterion reported "has not
    fired once in 0 of 8 cycles": not a sampling artefact — the other half of the same measurement — but a threshold
    above the plant's own ceiling. Both halves had to be wrong for the same criterion to be inert for so long.
    """
    from control.scripted import GRIPPER_GRASP_FRACTION, grasp_force_for

    assert grasp_force_for(0.002, 2000.0) == pytest.approx(2.0), "the cube's derived per-jaw threshold"
    assert grasp_force_for(0.002, 2000.0, fraction=1.0) == pytest.approx(4.0), "the press's own force is the ceiling"
    assert 15.0 / 2000.0 == pytest.approx(0.0075), "15 N is 7.5 mm of deflection, against a 2 mm press"
    assert GRIPPER_GRASP_FRACTION < 1.0, (
        "the full press is not reachable: the pads rest on the object's support width at the contact height, which is "
        "the nominal radius only if the object is exactly square in the jaws, and penetration takes some back"
    )

    with pytest.raises(ValueError, match="stiffness must be positive"):
        grasp_force_for(0.002, 0.0)
    with pytest.raises(ValueError, match="fraction must be in"):
        grasp_force_for(0.002, 2000.0, fraction=0.0)


def test_a_jaw_the_object_stopped_reads_positive_and_one_still_travelling_reads_negative():
    """The criterion's *sign* is the instrument: only a jaw something is holding back can be carrying a grip.

    The contact sensor cannot answer this — one close read 0.0 N and 72.4 N on consecutive steps — while a finger is a
    spring driving a position, so where it ended up relative to its own command *is* the load, exactly, with no contact
    model in between. The two signs are the two cases and there is no third: behind its command means the object stopped
    it, ahead of its command means it is still on its way.
    """
    from control.scripted import PickPlaceScriptedController

    blocked = _FakeFingerEnv(positions=(0.0304, 0.0304))
    controller = _finger_controller(blocked)
    torch.testing.assert_close(
        controller._jaw_load_of(blocked), torch.full((1, 2), 4.8), rtol=1e-5, atol=1e-4,
        msg="2.4 mm behind the command on a 2000 N/m finger is 4.8 N of load",
    )

    travelling = _FakeFingerEnv(positions=(0.0270, 0.0270))
    controller = _finger_controller(travelling)
    torch.testing.assert_close(
        controller._jaw_load_of(travelling), torch.full((1, 2), -2.0), rtol=1e-5, atol=1e-4,
        msg="a jaw that has not reached its command is pulling the other way, not gripping",
    )

    # Direction is not the whole test either: what the threshold reads is the *worse* jaw, so a load on one side and a
    # free jaw on the other is not a grip. That asymmetry is the failure the criterion was introduced for.
    one_sided = _FakeFingerEnv(positions=(0.0304, 0.0270))
    controller = _finger_controller(one_sided)
    load = controller._jaw_load_of(one_sided)
    assert float(load.min()) < 0.0 < float(load.max()), "one jaw loaded and the other free has to read as both"
    assert not bool((load >= 2.0).all()), "and it must fail a threshold both jaws are required to clear"


def test_an_environment_without_fingers_falls_back_to_the_contact_sensor():
    """A fake environment is a supported shape, not a degraded one: the criterion has to stay answerable without a servo.
    """
    env = _FakeEnvWithGripper()
    env.forces = torch.tensor([[1.5, 2.5]])
    from control.scripted import PickPlaceScriptedController

    controller = PickPlaceScriptedController()
    assert controller._finger_joint_ids is None
    torch.testing.assert_close(controller._jaw_load_of(env), env.forces)
    assert controller.grasp_force == pytest.approx(4.0), "and the criterion keeps the value the module ships"


def test_the_grip_criterion_is_resolved_from_the_environment_it_runs_against():
    """**The criterion's instrument and threshold are chosen from the plant, and for a while they were chosen by nobody.**

    The four lines that read the fingers' springs off the robot sat at the end of ``_ensure_ready`` and, after a later
    insertion, **below two returns inside** ``carry_profile_for``: unreachable, so on every real scene
    ``_finger_joint_ids`` stayed ``None`` and the criterion silently fell back to the contact sensor — the derived
    threshold the docstrings quote never existed at all, and ``grasp_force`` kept the module's own 4.0 N. Nothing caught
    it because the tests that exercise the finger path arm those two fields *by hand*; this one asks the object that
    resolves them, which is what a regression test for a call site has to do.
    """
    from control.scripted import PickPlaceScriptedController, grasp_force_for

    env = _FakeFingerEnv()
    controller = PickPlaceScriptedController()
    controller._ensure_ready(env)

    assert controller._finger_joint_ids == (7, 8), (
        "the fingers the environment publishes, at the columns it puts them: before the fix this was None on every "
        "scene, because the assignment sat after two returns"
    )
    assert controller.grasp_force == pytest.approx(grasp_force_for(0.002, 2000.0)) == pytest.approx(2.0), (
        "the criterion is the fraction of the press the fingers can deliver, not the module's fallback"
    )
    assert controller._finger_stiffness is not None
    torch.testing.assert_close(controller._finger_stiffness, torch.full((1, 2), 2000.0))


@pytest.mark.parametrize("approach,pitch", [("side", 0), ("side", 45), ("top", 45)])
def test_side_pitch_keeps_the_wrist_above_the_contact(approach, pitch):
    from control.scripted import PickPlaceScriptedController
    env = _FakeFingerEnv()
    env.cfg.grasp_approach = approach
    env.cfg.side_grasp_pitch_deg = pitch
    controller = PickPlaceScriptedController()
    controller._ensure_ready(env)
    axis = controller._approach_axis
    assert float(axis.norm()) == pytest.approx(1.0)
    if approach == "top":
        torch.testing.assert_close(axis, torch.tensor([0., 0., -1.]))
    elif pitch:
        assert axis[1] < 0 and axis[2] < 0
        assert float(axis[1]) == pytest.approx(float(axis[2]))
    else:
        torch.testing.assert_close(axis, torch.tensor([0., -1., 0.]))


def test_the_close_ends_on_the_pads_when_the_jaws_carry_them():
    """**A jaw with a gel in front of it never touches the object, so the criterion has to read the gel.**

    Measured on this scene with both pads pressing a 60 mm cube to **1.92-1.94 mm** each: the fingers read
    **0.0016 N** at the deepest press — the servo lag of the close's own 0.05 mm-per-step ramp, and three orders
    below the 2.0 N a bare finger derives — while the jaw contact sensors read exactly **0.00 N**, because a pad's contact is a particle interaction no
    rigid-body sensor sees. A criterion read off either is therefore a criterion that can never fire, and that is what a
    cycle with pads did: it was still in ``close`` at control step **300** and never lifted.

    What a pad *can* say is its own depth, and what this pins is the three ways that answer is used: both jaws over
    :data:`~control.scripted.PAD_GRASP_PRESS` verifies a grip, one jaw under it does not, and a sheet with a pad on one
    jaw only is a one-sided press rather than a grip — with the contact sensor read at every step and never believed.
    """
    from control.scripted import (
        GRIPPER_GRASP_STEPS,
        PAD_GRASP_PRESS,
        PHASES,
        PickPlaceScriptedController,
    )

    close = next(phase for phase in PHASES if phase.name == "close")
    env = _FakeEnvWithGripper()
    env.presses = torch.full((env.num_envs, 2), 2.0 * PAD_GRASP_PRESS)
    env.pad_presses = lambda: env.presses
    env.forces = torch.zeros((env.num_envs, 2))
    controller = PickPlaceScriptedController()
    controller.gripper_action = _FakeGripperAction()
    controller._gripper_width = torch.full((env.num_envs,), 0.037)

    def run_close(steps: int) -> None:
        """Runs ``steps`` of the close's own update, which is what sets the criterion's debounce."""
        controller._touched = torch.zeros((env.num_envs,), dtype=torch.bool)
        controller._grasped = torch.zeros((env.num_envs,), dtype=torch.bool)
        controller._grasp_steps = torch.zeros((env.num_envs,), dtype=torch.int32)
        for _ in range(steps):
            controller._gripper_channel(close, env)

    assert float(env.jaw_forces().abs().max()) == 0.0, "the premise: a jaw carrying a pad reports nothing"
    run_close(GRIPPER_GRASP_STEPS)
    assert bool(controller._grasped.all()), "both pads over the threshold is a verified grip, contact sensor or not"
    assert controller._pad_press is not None and float(controller._pad_press.min()) == pytest.approx(
        2.0 * PAD_GRASP_PRESS, abs=1e-9
    ), "and the depth it decided on is kept, because a verdict without its instrument is not checkable"

    env.presses = torch.tensor([[2.0 * PAD_GRASP_PRESS, 0.5 * PAD_GRASP_PRESS]])
    run_close(GRIPPER_GRASP_STEPS)
    assert not bool(controller._grasped.any()), "one jaw short is not a grip, however hard the other one presses"

    controller._finger_joint_ids = (7, 8)
    env.presses = torch.full((env.num_envs, 1), 2.0 * PAD_GRASP_PRESS)
    run_close(GRIPPER_GRASP_STEPS)
    assert not bool(controller._grasped.any()), (
        "a sheet with a pad on one jaw only presses one side of the object, and the hand has two jaws: the columns are "
        "counted, so this cannot read as a two-sided grip"
    )


def test_the_close_crawls_where_a_pad_meets_the_object_and_not_where_its_face_would():
    """The rate gate is a *distance*, and with a pad the distance is not the jaw face's.

    A pad's contact surface reaches ``GEL_PARTICLE_RADIUS + PAD_SOFT_CONTACT_MARGIN`` = **0.75 mm** past the face the
    gel is stated at, which is fifteen control steps of the crawl — so with pads the object is met *before*
    :data:`~control.scripted.GRIPPER_CRAWL_MARGIN` opens the gate, and the close spends those steps at the coarse rate
    unless something says it has touched. The contact sensor cannot: a jaw carrying a pad reports 0.00 N. The pad's own
    depth can, and this is that latch.
    """
    from control.scripted import (
        GRIPPER_APPROACH_STEP,
        GRIPPER_CRAWL_MARGIN,
        GRIPPER_PRESS_STEP,
        PAD_GRASP_PRESS,
        PHASES,
        PickPlaceScriptedController,
    )

    close = next(phase for phase in PHASES if phase.name == "close")
    env = _FakeEnvWithGripper()
    env.forces = torch.zeros((env.num_envs, 2))
    env.presses = torch.full((env.num_envs, 2), 4.0 * PAD_GRASP_PRESS)
    env.pad_presses = lambda: env.presses
    controller = PickPlaceScriptedController()
    controller.gripper_action = _FakeGripperAction()
    # Far from the endpoint, so nothing but the *touched* latch can be slowing the ramp down.
    controller._gripper_width = torch.full((env.num_envs,), _FakeGripperAction.closed_width + 10 * GRIPPER_CRAWL_MARGIN)
    controller._touched = torch.zeros((env.num_envs,), dtype=torch.bool)
    controller._grasped = torch.zeros((env.num_envs,), dtype=torch.bool)
    controller._grasp_steps = torch.zeros((env.num_envs,), dtype=torch.int32)

    width = float(controller._gripper_width[0])
    controller._gripper_channel(close, env)
    assert width - float(controller._gripper_width[0]) == pytest.approx(GRIPPER_PRESS_STEP, abs=STEP_ABS), (
        "a pad reading four times the threshold has met something, and the close has to be crawling by then"
    )
    assert GRIPPER_PRESS_STEP < GRIPPER_APPROACH_STEP, "the two rates are the two ends of this assertion"


def test_the_closing_axis_is_the_objects_own_face_nearest_the_jaws():
    """A free spin is fine for a surface of revolution and wrong for a flat face, so the axis is aimed at the face.

    Measured on the 60 mm cube: the free spin arrives **4.4 deg** off the cube's face normal, and over the pad's own
    40 mm face that is a **2.7 mm** gap change against a 2 mm press — the pads meet the cube on an edge, pinch one corner
    and squeeze it out at control step 153. What this pins is the arithmetic that removes it: the object's own axis
    nearest the jaws wins, its sign follows the jaw (a jaw is symmetric), the approach's own axis is never a candidate,
    and an axis the approach has flattened is not one either.
    """
    from control.scripted import CLOSING_AXIS_OBJECT, MIN_AXIS_PROJECTION, object_closing_axis

    approach = torch.tensor([0.0, 0.0, -1.0])
    identity = torch.eye(3, dtype=torch.float32).reshape(1, 3, 3)
    spun = torch.tensor([[-0.0786, -0.9969, 0.0]])
    face = torch.tensor([[0.0, -1.0, 0.0]])

    chosen = object_closing_axis(identity, approach, spun)
    torch.testing.assert_close(chosen, face, rtol=1e-6, atol=1e-6)
    assert float((chosen * spun).sum()) > 0.0, "the sign follows the jaw it is already closing with"
    assert abs(float((chosen * approach).sum())) < 1e-6, "and it is perpendicular to the approach, or the jaws stack"

    torch.testing.assert_close(
        object_closing_axis(identity, approach, torch.tensor([[0.9969, -0.0786, 0.0]])),
        torch.tensor([[1.0, 0.0, 0.0]]),
        rtol=1e-6,
        atol=1e-6,
    )

    # A cube yawed 40 degrees: its own y is 44.5 degrees from where the jaws point and its own x is 45.5, so its y wins
    # with the sign a symmetric jaw makes irrelevant — and the answer is the *turned* axis, not the world one, which is
    # the whole difference from a fixed axis.
    angle = math.radians(40.0)
    yawed = torch.tensor(
        [[[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]]
    )
    torch.testing.assert_close(
        object_closing_axis(yawed, approach, face),
        torch.tensor([[math.sin(angle), -math.cos(angle), 0.0]]),
        rtol=1e-6,
        atol=1e-6,
    )

    # Tumbled so its own y lies along the approach: that axis has no direction left to aim at, so its x is taken even
    # though `y` is the one the jaws are nearer to in the object's own frame. (The sign is the code's own tie-break:
    # with the candidate square across the jaws, both signs are the same grasp and the same size of turn.)
    tipped = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]])
    torch.testing.assert_close(
        object_closing_axis(tipped, approach, face), torch.tensor([[1.0, 0.0, 0.0]]), rtol=1e-6, atol=1e-6
    )
    assert MIN_AXIS_PROJECTION > 0.0 and CLOSING_AXIS_OBJECT == "object"

    # And with nothing at all to aim at the jaws keep the axis they have. Unreachable through the default candidates —
    # two orthonormal axes cannot both lie along the approach — so it is asked for by naming the approach's own axis.
    # The float32 normalisation of the axis it hands back is worth a few parts in a million; nothing here is tighter.
    torch.testing.assert_close(
        object_closing_axis(identity, approach, spun, axes=(2,)), spun, rtol=1e-5, atol=1e-5
    )


def test_the_close_does_not_hand_over_to_the_lift_without_a_verified_grip():
    """The close is a *gate*, not a shortcut: no verification, no lift.

    The phase used to end early the moment the criterion fired, and the criterion never fired, so the close always ran
    its budget and the lift that followed was unconditional — an object held by one jaw at a couple of newtons went up
    anyway. Now the budget still has to be spent (so the grip verified is the one the ramp really established) *and* the
    criterion has to hold at the end of it, so a cycle whose grip never verifies stops in the close instead of spending
    it.
    """
    from control.scripted import PickPlaceScriptedController

    controller = PickPlaceScriptedController()
    close = next(phase for phase in controller.phases if phase.name == "close")
    assert close.until_grasped, "the close is the phase that owns the grip decision"
    controller._phase_index = controller.phases.index(close)
    controller._phase_goal = torch.zeros((1, 3))
    controller._phase_steps = close.hold_steps + 50

    controller._grasped = torch.zeros((1,), dtype=torch.bool)
    controller._advance_if_done(close, torch.zeros((1, 3)))
    assert controller.phase == "close", "an unverified grip was allowed to lift"

    controller._grasped = torch.ones((1,), dtype=torch.bool)
    controller._advance_if_done(close, torch.zeros((1, 3)))
    assert controller.phase == "lift", "a verified grip has to hand over"


def test_the_environment_can_override_the_grip_fraction():
    """The criterion is swept inside one scene, so it is read from the config for the reason the lift's profile is."""
    from control.scripted import GRIPPER_GRASP_FRACTION, PickPlaceScriptedController

    env = _FakeFingerEnv()
    assert PickPlaceScriptedController.grasp_fraction_for(env) == GRIPPER_GRASP_FRACTION

    env.cfg.grasp_fraction = 1.0
    assert PickPlaceScriptedController.grasp_fraction_for(env) == 1.0
