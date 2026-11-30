"""Independent physical acceptance examples (docs/02-tasks §15)."""

from dataclasses import replace
from tasks.interfaces import TaskState


def state(**kwargs):
    values = dict(
        target_pos=(0.48, 0.08, 0.02),
        reference_pos=(0.48, 0.08, 0.02),
        target_quat=(0, 0, 0, 1),
        target_lin_vel=(0, 0, 0),
        gripper_open_ratio=1.0,
        task_values={
            "angular_speed": 0.0,
            "jaw_force": 0.0,
            "invalid": False,
            "tool_clearance": 0.2,
        },
    )
    values.update(kwargs)
    return TaskState(**values)


def test_push_requires_stability_release_orientation_and_no_lifting():
    from tasks.push.cfg import PushCfg
    from tasks.push.task import PushTask

    task = PushTask(PushCfg())
    assert task.success_check(state()).success
    for change in (
        {"target_pos": (0.48, 0.091, 0.02)},
        {"target_lin_vel": (0.03, 0, 0)},
        {"target_pos": (0.48, 0.08, 0.05)},
        {"target_quat": (0, 0, 0.70710678, 0.70710678)},
        {"task_values": {"jaw_force": 2.0, "angular_speed": 0, "invalid": False}},
        {"task_values": {"jaw_force": 0.0, "angular_speed": 0, "invalid": True}},
    ):
        assert not task.success_check(state(**change)).success


def test_button_cannot_succeed_without_a_completed_press():
    from tasks.button.cfg import ButtonCfg
    from tasks.button.task import ButtonTask

    task = ButtonTask(ButtonCfg())
    good = {
        "pressed": True,
        "displacement": -0.00109,
        "joint_speed": 0,
        "jaw_force": 0,
        "invalid": False,
    }
    assert task.success_check(state(task_values=good)).success
    for key, value in (
        ("pressed", False),
        ("displacement", -0.015),
        ("joint_speed", 0.1),
        ("jaw_force", 2),
        ("invalid", True),
    ):
        assert not task.success_check(state(task_values={**good, key: value})).success


def test_peg_rejects_hovering_sidewall_overlap_and_unreleased_grip():
    from tasks.peg.cfg import PegCfg
    from tasks.peg.task import PegTask

    task = PegTask(PegCfg())
    good = state(target_pos=(0, 0, 0.05), reference_pos=(0, 0, 0))
    assert task.success_check(good).success
    assert not task.success_check(replace(good, target_pos=(0, 0, 0.09))).success
    assert not task.success_check(replace(good, target_pos=(0.01, 0, 0.05))).success
    assert not task.success_check(replace(good, gripper_open_ratio=0.0)).success


def test_push_success_is_translation_invariant():
    from tasks.push.cfg import PushCfg
    from tasks.push.task import PushTask

    task = PushTask(PushCfg())
    assert task.success_check(
        state(target_pos=(2.98, 2.58, 0.02), reference_pos=(2.98, 2.58, 0.02))
    ).success


def test_drawer_open_milestone_is_required_before_closed_acceptance():
    from tasks.drawer.cfg import DrawerCfg
    from tasks.drawer.task import DrawerTask

    task = DrawerTask(DrawerCfg())
    good = {
        "opened": True,
        "displacement": 0,
        "joint_speed": 0,
        "jaw_force": 0,
        "invalid": False,
    }
    assert task.success_check(state(task_values=good)).success
    assert not task.success_check(state(task_values={**good, "opened": False})).success
    assert not task.success_check(
        state(task_values={**good, "displacement": -0.04})
    ).success


def test_thread_cycle_requires_released_retention_and_reversal():
    from tasks.thread.cfg import ThreadCycleCfg
    from tasks.thread.task import ThreadCycleTask

    task = ThreadCycleTask(ThreadCycleCfg())
    good = {
        "engagement_lead_error": 0,
        "retained": True,
        "relative_height": 0.10,
        "turn": 0,
        "entry_turn": 0,
    }
    assert task.success_check(state(task_values=good)).success
    assert not task.success_check(
        state(task_values={**good, "retained": False})
    ).success
    assert not task.success_check(state(task_values={**good, "turn": 7})).success


def test_thread_fixture_has_a_collision_stud_at_the_controller_target():
    from pxr import Usd, UsdGeom, UsdPhysics
    from tasks.thread.cfg import ThreadCycleCfg

    cfg = ThreadCycleCfg()
    stage = Usd.Stage.Open(cfg.scene.tabletop.spawn.usd_path)
    root = stage.GetDefaultPrim()
    studs = [p for p in root.GetChildren() if p.GetName().startswith("stud_")]
    assert len(studs) == 1
    translation = (
        UsdGeom.Xformable(studs[0]).GetLocalTransformation().ExtractTranslation()
    )
    assert tuple(translation[:2]) == cfg.stud_slots[0]
    collisions = [
        p for p in Usd.PrimRange(studs[0]) if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert collisions, "visual geometry alone cannot engage a thread"


def test_push_goal_and_mass_configuration_reach_the_scene_without_leaking_defaults():
    from tasks.push.cfg import PushCfg

    varied = PushCfg(goal_xy=(0.51, 0.02), block_mass=0.30)
    assert varied.scene.goal.init_state.pos[:2] == (0.51, 0.02)
    assert varied.scene.block.spawn.mass_props.mass == 0.30
    baseline = PushCfg()
    assert baseline.scene.goal.init_state.pos[:2] == baseline.goal_xy
    assert baseline.scene.block.spawn.mass_props.mass == 0.15
