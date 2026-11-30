"""A changed task threshold must never reuse the previous spec identity (docs/02-tasks §14.7)."""

from dataclasses import replace
import pytest
from tasks.interfaces import TaskState
from tasks.eggs.cfg import EggCartonCfg
from tasks.eggs.task import EggCartonTask
from tasks.fruit.cfg import SliceFruitCfg
from tasks.fruit.task import SliceFruitTask
from tasks.ikea.cfg import IkeaTableCfg
from tasks.ikea.task import IkeaTableTask


@pytest.mark.parametrize(
    "cfg_type,task_type,field",
    [
        (EggCartonCfg, EggCartonTask, "lid_speed_max"),
        (EggCartonCfg, EggCartonTask, "seat_xy_tolerance"),
        (EggCartonCfg, EggCartonTask, "egg_tilt_max_deg"),
        (SliceFruitCfg, SliceFruitTask, "flesh_radius"),
        (SliceFruitCfg, SliceFruitTask, "board_top"),
        (IkeaTableCfg, IkeaTableTask, "align_xy"),
        (IkeaTableCfg, IkeaTableTask, "align_axis_deg"),
    ],
)
def test_changed_acceptance_changes_the_hash(cfg_type, task_type, field):
    cfg = cfg_type()
    before = task_type(cfg).spec.geometry_hash()
    setattr(cfg, field, getattr(cfg, field) + 0.001)
    assert task_type(cfg).spec.geometry_hash() != before


@pytest.mark.parametrize(
    "cfg_type,task_type",
    [
        (EggCartonCfg, EggCartonTask),
        (SliceFruitCfg, SliceFruitTask),
        (IkeaTableCfg, IkeaTableTask),
    ],
)
def test_missing_aggregate_measurements_are_not_success(cfg_type, task_type):
    state = TaskState(
        target_pos=(0, 0, 0), target_quat=(0, 0, 0, 1), reference_pos=(0, 0, 0)
    )
    assert not task_type(cfg_type()).success_check(state).success


def test_offline_egg_check_rejects_a_moving_closed_lid():
    task = EggCartonTask(EggCartonCfg())
    state = TaskState(
        target_pos=(0, 0, 0),
        target_quat=(0, 0, 0, 1),
        reference_pos=(0, 0, 0),
        task_values=dict(
            occupied=3, seated=3, lid_angle=0.0, lid_speed=0.0, max_egg_speed=0.0
        ),
    )
    assert task.success_check(state).success
    assert not task.success_check(
        replace(state, task_values={**state.task_values, "lid_speed": 1.0})
    ).success
