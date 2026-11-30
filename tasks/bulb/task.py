"""Bulb task contract and offline acceptance (docs/02-tasks §14)."""

import math
from dataclasses import dataclass

from tasks.interfaces import Task
from tasks.spec import (
    ActionSpec,
    ObservationGroup,
    ObservationKind,
    ObservationSpec,
    SuccessSpec,
    TaskSpec,
    camera_groups,
    stated_appearance,
    stated_mount,
)


@dataclass(frozen=True)
class BulbCheck:
    aligned: bool
    upright: bool
    seated: bool
    rotated: bool
    released: bool
    settled: bool

    @property
    def success(self):
        return not self.failed_conditions()

    def failed_conditions(self):
        return tuple(
            name
            for name in (
                "aligned",
                "upright",
                "seated",
                "rotated",
                "released",
                "settled",
            )
            if not getattr(self, name)
        )

    def to_dict(self):
        return {
            name: getattr(self, name)
            for name in (
                "aligned",
                "upright",
                "seated",
                "rotated",
                "released",
                "settled",
                "success",
            )
        }


class BulbTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = TaskSpec(
            task_id=cfg.meta.task_id,
            version=cfg.meta.version,
            workflow=cfg.meta.workflow,
            description=cfg.meta.description,
            tags=tuple(cfg.meta.tags),
            requires=tuple(cfg.meta.requires),
            observations=ObservationSpec(
                concatenate_dim=-1,
                groups=(
                    ObservationGroup(
                        name="policy",
                        kind=ObservationKind.STATE,
                        dim=16,
                        terms=("joint_pos_rel", "joint_vel_rel", "gripper_joint_pos"),
                    ),
                    ObservationGroup(
                        name="privileged",
                        kind=ObservationKind.STATE,
                        dim=17,
                        terms=(
                            "object_pos_in_base",
                            "object_quat_in_base",
                            "object_lin_vel",
                            "goal_pos_in_base",
                            "gripper_open_ratio",
                            "gripper_contact_forces",
                            "thread_turn",
                        ),
                    ),
                    *camera_groups(cfg),
                ),
            ),
            action=ActionSpec(
                dim=8,
                arm_dim=7,
                gripper_dim=1,
                gripper_closed_positive=False,
                scale=(0.5,) * 7 + (1.0,),
                clip=4.0,
                closed_value=-1.0,
                open_value=1.0,
            ),
            success=SuccessSpec(
                kind="bulb_threaded",
                hold_s=cfg.episode.success_hold_s,
                max_object_speed=cfg.success_max_object_speed,
                upright_threshold=math.cos(math.radians(cfg.align_axis_deg)),
            ),
            metadata={
                "objects": ["bulb", "socket"],
                "robot": cfg.robot,
                "scenery": cfg.scenery,
                "seat_z": cfg.seat_z,
                "align_xy": cfg.align_xy,
                "minimum_thread_turn": cfg.minimum_thread_turn,
                "success_max_angular_speed": cfg.success_max_angular_speed,
                "gripper_closed_q": cfg.gripper_closed_q,
                "gripper_open_q": cfg.gripper_open_q,
                "control_dt": cfg.sim.dt * cfg.decimation,
                "episode_length_s": cfg.episode.length_s,
                "goal_gap": cfg.goal_gap,
                "place_z_offset": cfg.place_z_offset,
                "camera_views": list(cfg.sensors.views),
                "camera_mounts": {
                    view: stated_mount(cfg.sensors, view) for view in cfg.sensors.views
                },
                "appearance": stated_appearance(cfg.appearance),
            },
        )

    def success_check(self, state):
        dx, dy, dz = (a - b for a, b in zip(state.target_pos, state.reference_pos))
        x, y, _, _ = state.target_quat
        values = getattr(state, "task_values", {})
        speed = math.sqrt(sum(float(v) ** 2 for v in state.target_lin_vel))
        return BulbCheck(
            math.hypot(dx, dy) <= self.cfg.align_xy,
            1 - 2 * (x * x + y * y) >= math.cos(math.radians(self.cfg.align_axis_deg)),
            0.015 <= dz <= self.cfg.seat_z,
            values.get("thread_turn", 0.0) >= self.cfg.minimum_thread_turn,
            state.gripper_open_ratio >= 0.9,
            speed < self.cfg.success_max_object_speed
            and values.get("angular_speed", float("inf"))
            < self.cfg.success_max_angular_speed,
        )
