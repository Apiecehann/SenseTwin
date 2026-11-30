"""The waypoints the scripted cycle aims at, and the tolerances it holds them to.

They are built from the object's own pose and the heights the task declares rather than from a tuned constant, so the
cases pin the points themselves: where a hold freezes, how high a grasp sits, what a lift raises, and which axis a side
grasp closes on. The environment they are asked of is the fake in `_controllers_scene`.
"""

from __future__ import annotations

import pytest
import torch

from _controllers_scene import (
    _FakeCfgWithGraspHeight,
    _FakeCfgWithPlaceHeight,
    _FakeCfgWithSideHeight,
    _FakeCup,
    _FakeEnv,
)


def test_pick_place_hold_phases_reuse_the_previous_target():
    """The `release` phase must keep the tool where the previous phase left it, not move it.

    Selected by *target* rather than by `hold_steps`: the close also waits a fixed number of steps, but it re-aims at
    the live cup, so "waits" and "holds a frozen target" are no longer the same thing.
    """
    from control.scripted import PHASES, PickPlaceScriptedController

    env = _FakeEnv(num_envs=3)
    controller = PickPlaceScriptedController()
    held = torch.tensor([[0.4, 0.0, 0.1]]).repeat(3, 1)
    controller._hold_target = held.clone()
    hold_phase = next(phase for phase in PHASES if phase.target == "hold")
    assert hold_phase.hold_steps > 0, "a hold phase is also a waiting phase"
    target = controller._target_for(hold_phase, env)
    torch.testing.assert_close(target, held)

    controller._phase_start = held.clone()
    controller._phase_goal = held.clone()
    controller._travel_steps = 20
    controller._phase_steps = 5
    torch.testing.assert_close(controller._reference(hold_phase), held)


def test_pick_place_takes_the_grasp_height_from_the_environment():
    """The grasp height is a geometric consequence of the object, so the task must be able to declare it.

    Regression: the script carried a tuned constant (0.025) which is 20 mm *below* the top rim of a 90 mm cup, so the
    palm drove into the rim during the descent. Measured then: the cup was pushed 14 mm sideways and tipped over while
    the *jaw* contact forces stayed at exactly 0.0 N, because the collision was on the hand. Half the cup's height
    puts the finger origins level with the rim.
    """
    from control.scripted import GRASP_Z_OFFSET, PHASES, PickPlaceScriptedController

    phase = next(p for p in PHASES if p.target == "cup_grasp")
    declared = _FakeEnv(num_envs=3)
    declared.cfg = _FakeCfgWithGraspHeight()
    fallback = _FakeEnv(num_envs=3)

    with_declaration = PickPlaceScriptedController()._target_for(phase, declared)
    with_fallback = PickPlaceScriptedController()._target_for(phase, fallback)

    # `_FakeEnv`'s live cup pose is 2 mm below the captured reset position, so the base z is the live one.
    live_z = 0.0438
    assert float(with_declaration[0, 2]) == pytest.approx(live_z + 0.045, abs=1e-6)
    assert float(with_fallback[0, 2]) == pytest.approx(live_z + GRASP_Z_OFFSET, abs=1e-6)
    assert float(with_declaration[0, 2]) > float(with_fallback[0, 2]), "the declared height is the shallower grasp"


def test_pick_place_takes_the_place_height_from_the_environment():
    """A goal that is a *raised surface* is a different point, so the task must be able to declare it.

    The cube-in-plate task sets its object down **on** a plate: driven to the plate's own origin the cube's origin lands
    half a plate thickness *inside* it, and the cube is squeezed out sideways rather than set down — which is what the
    controller did before this field existed. `place_z_offset` is that difference (34 mm for an 8 mm plate and a 60 mm
    cube), and the cup family leaves it at 0 because its goal is on the same surface as its reference object.
    """
    from control.scripted import GRASP_Z_OFFSET, PHASES, PickPlaceScriptedController

    phase = next(p for p in PHASES if p.target == "goal_grasp")
    declared = _FakeEnv(num_envs=3)
    declared.cfg = _FakeCfgWithPlaceHeight()
    fallback = _FakeEnv(num_envs=3)

    with_declaration = PickPlaceScriptedController()._target_for(phase, declared)
    with_fallback = PickPlaceScriptedController()._target_for(phase, fallback)

    # The reference object's *live* pose is 2 mm below the captured reset position, so the base z is the live one.
    live_z = 0.0438
    assert float(with_declaration[0, 2]) == pytest.approx(live_z + 0.034 + GRASP_Z_OFFSET, abs=1e-6)
    assert float(with_fallback[0, 2]) == pytest.approx(live_z + GRASP_Z_OFFSET, abs=1e-6)
    # The lateral goal is untouched: this is a height, not a second way of saying where the object goes.
    assert float(with_declaration[0, 1]) == pytest.approx(float(with_fallback[0, 1]), abs=1e-6)


def test_the_descend_hands_the_close_an_error_no_bigger_than_the_press():
    """The pads begin closing the moment the descend ends, so its tolerance *is* the lateral error at first contact.

    Measured on the 60 mm cube — the object with nothing to self-centre on, unlike a cone: with the 8 mm this phase used
    to tolerate, the tool handed the close a **5.1 mm** lateral error, the first pad to arrive shoved the cube **30 mm**
    across the table before the second one reached it, and the close finished against 237/450 N with the cube already
    out of reach. A tolerance larger than the press cannot be safe on any object, and the press is what bounds it.
    """
    from tasks.move_cup.assets import CupSpawnMode
    from tasks.move_cup.cfg import cup_grasp_interference

    from control.scripted import PHASES

    descend = next(phase for phase in PHASES if phase.name == "descend")
    press = cup_grasp_interference(CupSpawnMode.CUBE)
    assert descend.tolerance <= press, (
        f"the descend tolerates {descend.tolerance * 1000:.2f} mm while the pads press only {press * 1000:.2f} mm; "
        "an error bigger than the press puts one pad on the object before the other"
    )


def test_the_lifted_waypoints_raise_the_grasp_point_rather_than_the_object():
    """A lift raises the point the grasp was made from — for a side grasp that is 42 mm off the object's axis.

    Regression, measured on the shipped side cycle: both lifted targets were built as ``object + (0, 0, LIFT_HEIGHT)``,
    which drops :data:`~control.scripted.SIDE_TOOL_REACH`. The tool therefore slid **40 mm along the approach axis** with
    the pads closed, in a phase whose only job is to go up, and it bulldozed the cup **35 mm across the table** with it
    (the cup's ``y`` went -0.0005 -> -0.0354 m between the first and last step of the lift). The same expression also
    ignored the grasp height: it asked for the tool 105 mm *higher relative to the cup* than a 45 mm grip allows, so the
    pads climbed the cone onto the lip and jammed under it — the cup's origin topped out at 0.086 m and did not rise
    again while the tool kept going, which reads on a video as the cup ignoring the lifting claw.
    """
    from control.scripted import LIFT_HEIGHT, SIDE_PHASES, SIDE_TOOL_REACH, PickPlaceScriptedController

    env = _FakeEnv(num_envs=3)
    env.cfg = _FakeCfgWithSideHeight()
    controller = PickPlaceScriptedController()
    controller._approach = "side"
    controller._approach_axis = torch.tensor([0.0, -1.0, 0.0])
    controller._frozen_axes = (1, 2)

    def target_of(name: str) -> torch.Tensor:
        phase = next(p for p in SIDE_PHASES if p.name == name)
        return controller._target_for(phase, env)

    for grasp_name, lift_name in (("descend", "lift"), ("place", "move")):
        grasp, lifted = target_of(grasp_name), target_of(lift_name)
        torch.testing.assert_close(lifted[:, :2], grasp[:, :2], atol=1e-6, rtol=0.0)
        assert float(lifted[0, 2]) - float(grasp[0, 2]) == pytest.approx(LIFT_HEIGHT, abs=1e-6)

    # The reach is what the side grasp is *for*, so state it directly: the tool is one reach off the cup's axis and
    # stays there, instead of the object's own ``x, y`` pulling it in.
    lifted = target_of("lift")
    cup = env.scene["cup_yellow"].data.body_link_pose_w.torch[0, 0, :3]
    assert float(lifted[0, 1] - cup[1]) == pytest.approx(SIDE_TOOL_REACH, abs=1e-6)
    assert float(lifted[0, 0] - cup[0]) == pytest.approx(0.0, abs=1e-6)


def test_a_side_grasp_aims_at_the_objects_axis_not_its_base_pose():
    """An asset's pose is its base; the pads meet the object at the height they close at.

    Regression, measured on the shipped side cycle: the close leans the cup to 5.7 degrees, and the axis 44 mm up then
    sits **5.2 mm from the base centre in x and 4.3 mm in y** while the object's 2.283 mm wall allows a press of only
    **0.783 mm** per side. Aiming at the base therefore misplaces the pads by about eight presses, one pad carries the
    whole squeeze, the net contact is lateral, and the cup is pushed out sideways — measured, 12.6 mm in one close,
    which a symmetric squeeze cannot do.
    """
    import math

    from control.scripted import SIDE_PHASES, SIDE_TOOL_REACH, PickPlaceScriptedController

    tilt = 0.1  # rad, about +y, so the cup's axis leans in +x
    quaternion = torch.tensor([0.0, math.sin(tilt / 2.0), 0.0, math.cos(tilt / 2.0)], dtype=torch.float32)
    height = 0.045

    env = _FakeEnv(num_envs=3)
    env.cfg = _FakeCfgWithSideHeight()
    env.scene["cup_yellow"] = _FakeCup((0.36, 0.00, 0.0438), 3, quaternion)
    controller = PickPlaceScriptedController()
    controller._approach = "side"
    controller._approach_axis = torch.tensor([0.0, -1.0, 0.0])
    controller._frozen_axes = (1, 2)

    phase = next(p for p in SIDE_PHASES if p.name == "descend")
    target = controller._target_for(phase, env)

    # The axis at the pad height, not the base: the lean moves it by ``height * tan(tilt)``, which is 4.5 mm here and
    # is the whole point — the base-aimed target is a different point by more than the press is deep.
    on_axis = 0.36 + height * math.tan(tilt)
    assert float(target[0, 0]) == pytest.approx(on_axis, abs=1e-6)
    assert float(target[0, 0]) - 0.36 == pytest.approx(0.0045, abs=1e-4)
    assert float(target[0, 2]) == pytest.approx(0.0438 + height, abs=1e-6), "the height is unchanged by the aim"
    # The reach is measured from the axis too, so the pads stay on the line the object is actually on.
    assert float(target[0, 1] - 0.0) == pytest.approx(SIDE_TOOL_REACH, abs=1e-6)


def test_an_upright_cup_is_not_moved_by_the_axis_aim():
    """The correction has to vanish when the object is upright, or it is a shift rather than a correction."""
    from control.scripted import SIDE_PHASES, SIDE_TOOL_REACH, PickPlaceScriptedController

    env = _FakeEnv(num_envs=3)
    env.cfg = _FakeCfgWithSideHeight()
    controller = PickPlaceScriptedController()
    controller._approach = "side"
    controller._approach_axis = torch.tensor([0.0, -1.0, 0.0])
    controller._frozen_axes = (1, 2)

    phase = next(p for p in SIDE_PHASES if p.name == "descend")
    target = controller._target_for(phase, env)

    assert float(target[0, 0]) == pytest.approx(0.36, abs=1e-6)
    assert float(target[0, 1] - 0.0) == pytest.approx(SIDE_TOOL_REACH, abs=1e-6)
    assert float(target[0, 2]) == pytest.approx(0.0438 + 0.045, abs=1e-6)


def test_pick_place_hold_phase_without_a_previous_target_fails_loudly():
    from control.scripted import PHASES, PickPlaceScriptedController

    env = _FakeEnv(num_envs=3)
    controller = PickPlaceScriptedController()
    # Selected by *target*, not by `hold_steps`: the close phase also waits a fixed number of steps now, but it
    # re-aims at the live cup rather than holding the previous goal, so it is not a hold phase.
    hold_phase = next(phase for phase in PHASES if phase.target == "hold")
    with pytest.raises(RuntimeError, match="no previous target"):
        controller._target_for(hold_phase, env)


def test_only_the_close_phase_tracks_the_object_live():
    """Every other phase freezes its target at entry; the close re-aims, and that asymmetry is deliberate.

    A moving target with a lagging position loop is what made the first attempt overshoot, so `live` is opt-in and
    must stay confined to the phase that needs it — the one where the jaws are commanded past the object's surface and
    a lateral offset becomes a push instead of a grip.
    """
    from control.scripted import PHASES

    live = [phase.name for phase in PHASES if phase.live]
    assert live == ["close"], f"expected only the close to re-aim, got {live}"
    close = next(phase for phase in PHASES if phase.name == "close")
    assert close.target == "cup_grasp" and close.hold_steps > 0, "the close still waits for contact to settle"


def test_a_live_phase_reaims_in_the_plane_but_not_in_height():
    """The close follows the cup sideways and holds its own height — and the asymmetry is load-bearing.

    Re-aiming in `z` too makes the loop unstable in the very case it exists for. The pads settle onto the cup during
    the descent and push it down; a live target then follows the sinking cup down, which presses the pads in further.
    Measured, that runaway drove the cup 42 mm into the table.
    """
    from control.scripted import GRASP_Z_OFFSET, PHASES, PickPlaceScriptedController

    env = _FakeEnv(num_envs=3)
    controller = PickPlaceScriptedController()
    close = next(phase for phase in PHASES if phase.name == "close")
    controller._enter_phase(close, env, torch.tensor([[0.60, 0.0, 0.25]]).repeat(3, 1))

    frozen_z = float(controller._phase_goal[0, 2])
    assert frozen_z == pytest.approx(0.0438 + GRASP_Z_OFFSET), "the height comes from where the phase found it"

    # Move the cup laterally *and* downwards, as a squeeze does, then re-aim. Environment 0 targets cup_yellow.
    env.scene["cup_yellow"].data._positions = torch.tensor([[0.63, 0.02, 0.0]] * 3, dtype=torch.float32)
    reaimed = controller._reaim_in_plane(close, env)

    assert float(reaimed[0, 0]) == pytest.approx(0.63), "the lateral re-aim must still track the cup"
    assert float(reaimed[0, 1]) == pytest.approx(0.02)
    assert float(reaimed[0, 2]) == pytest.approx(frozen_z), "the height must NOT follow the cup down"

def test_top_approach_clears_a_tall_leg():
    from control.scripted import PHASES, PickPlaceScriptedController
    env=_FakeEnv(num_envs=3)
    env.cfg=_FakeCfgWithGraspHeight()
    env.cfg.grasp_z_offset=.314
    controller=PickPlaceScriptedController()
    above=controller._target_for(next(p for p in PHASES if p.target=="cup_above"),env)
    grasp=controller._target_for(next(p for p in PHASES if p.target=="cup_grasp"),env)
    assert bool((above[:,2]>=grasp[:,2]+.0499).all())
