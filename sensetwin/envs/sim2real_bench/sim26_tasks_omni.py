"""SenseTwin Sim-26 Finalized Omni-Modal Suite (O01–O05: 3 single-arm Franka + 2 bimanual ALOHA 2,
all sharing the 150x150 mm matte anodized blue scissor jack + BOYA BY-MM1 48 kHz desktop microphone)."""
from __future__ import annotations

import math

from .aud01_props import microphone
from .harness import BenchTaskDef
from .omni_01_03_single import (
    task_omni_01_power_drill_screw as _o01,
    task_omni_02_board_slot_insertion as _o02,
    task_omni_03_snap_lock_lunchbox as _o03,
)
from .omni_04_05_bimanual import (
    task_omni_04_bimanual_stapler as _o04,
    task_omni_05_bimanual_slot_battery as _o05,
)
from .task_kit import rigid_cfg, yaw_quat


def _with_omni_microphone(task: BenchTaskDef) -> BenchTaskDef:
    """Attach the shared BOYA BY-MM1 48 kHz cardioid microphone to both build_entities and build_entities_variant."""
    orig_build = task.build_entities
    orig_var = task.build_entities_variant
    pos = {
        "omni_04_bimanual_stapler": (0.635, -0.195, 0.0),
        "omni_05_bimanual_slot_battery": (0.635, +0.185, 0.0),
    }.get(task.task_id, (0.720, +0.175, 0.0))
    yaw = math.atan2(-pos[1], 0.465 - pos[0])

    def _add_mic(ents: dict):
        return {**ents, "microphone": rigid_cfg("BOYA_BY_MM1", microphone(), pos, yaw_quat(yaw), kinematic=True)}

    task.build_entities = lambda: _add_mic(orig_build())
    if orig_var is not None:
        task.build_entities_variant = lambda vid=0: _add_mic(orig_var(vid))
    return task


def task_omni_01_power_drill_screw() -> BenchTaskDef:
    return _with_omni_microphone(_o01())


def task_omni_02_board_slot_insertion() -> BenchTaskDef:
    return _with_omni_microphone(_o02())


def task_omni_03_snap_lock_lunchbox() -> BenchTaskDef:
    return _with_omni_microphone(_o03())


def task_omni_04_bimanual_stapler() -> BenchTaskDef:
    return _with_omni_microphone(_o04())


def task_omni_05_bimanual_slot_battery() -> BenchTaskDef:
    return _with_omni_microphone(_o05())


def get_omni_sim26_tasks() -> list[BenchTaskDef]:
    return [
        task_omni_01_power_drill_screw(),
        task_omni_02_board_slot_insertion(),
        task_omni_03_snap_lock_lunchbox(),
        task_omni_04_bimanual_stapler(),
        task_omni_05_bimanual_slot_battery(),
    ]
