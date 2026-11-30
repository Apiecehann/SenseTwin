"""Task gains survive asset binding without modifying a shared robot profile."""
from copy import deepcopy
from types import SimpleNamespace as NS
import pytest
pytest.importorskip('warp')
from tasks.env_scene import _apply_robot_actuator_overrides


def fixture(settings=None):
    robot=NS(actuators={
        'panda_shoulder':NS(stiffness=400.,damping=80.,effort_limit_sim=87.),
        'panda_forearm':NS(stiffness=400.,damping=80.,effort_limit_sim=12.),
        'panda_hand':NS(stiffness=2000.,damping=100.,effort_limit_sim=200.),
    })
    return NS(scene=NS(robot=robot),robot_actuator_overrides=settings or {}),robot


def test_empty_or_other_robot_keeps_the_original_profile_object():
    for settings in ({},{'other_robot':{'panda_shoulder':{'stiffness':1600.}}}):
        cfg,robot=fixture(settings)
        _apply_robot_actuator_overrides(cfg,'franka_panda')
        assert cfg.scene.robot is robot


def test_task_arm_gains_leave_gripper_limits_and_shared_profile_unchanged():
    settings={'franka_panda':{name:{'stiffness':1600.,'damping':320.}
        for name in ('panda_shoulder','panda_forearm')}}
    cfg,robot=fixture(settings);before=deepcopy(robot)
    _apply_robot_actuator_overrides(cfg,'franka_panda')
    assert cfg.scene.robot is not robot and robot==before
    assert cfg.scene.robot.actuators['panda_hand']==before.actuators['panda_hand']
    for name in ('panda_shoulder','panda_forearm'):
        actual=cfg.scene.robot.actuators[name]
        assert (actual.stiffness,actual.damping)==(1600.,320.)
        assert actual.effort_limit_sim==before.actuators[name].effort_limit_sim


@pytest.mark.parametrize('override',[
    {'missing':{'stiffness':1600.}},
    {'panda_shoulder':{'effort_limit_sim':200.}},
    {'panda_shoulder':{'damping':float('nan')}},
    {'panda_shoulder':{'stiffness':-1.}},
])
def test_invalid_declaration_does_not_partially_replace_the_robot(override):
    cfg,robot=fixture({'franka_panda':override});before=deepcopy(robot)
    with pytest.raises(ValueError):_apply_robot_actuator_overrides(cfg,'franka_panda')
    assert cfg.scene.robot is robot and robot==before
