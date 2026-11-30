"""The move-cup task: identity, declared observation surface, and the success predicate.

Pure module — no simulator, no torch, no warp. The task object is what a run directory records, what a sweep planner
prices, and what the parity test uses as the reference for the device-side kernels.
"""

from __future__ import annotations

from typing import Any, Mapping

from tasks.spec import (
    ActionSpec,
    ObservationGroup,
    ObservationKind,
    ObservationSpec,
    SuccessSpec,
    TaskSpec,
    camera_groups,
    force_groups,
    stated_appearance,
    stated_mount,
)
from tasks.interfaces import SuccessCheck, Task, TaskState
from tasks.move_cup.assets import CUP_BASE_XY, CUP_COLORS, CUP_HEIGHT, CUP_RADIUS, TABLE_HEIGHT
from tasks.move_cup.success import move_cup_success

__all__ = ["MoveCupTask", "POLICY_GROUP", "PRIVILEGED_GROUP"]

POLICY_GROUP = "policy"
PRIVILEGED_GROUP = "privileged"

_ARM_DIM = 7
_GRIPPER_DIM = 2
_CUP_POS_DIM = 3
_CUP_QUAT_DIM = 4
_GOAL_POS_DIM = 3
_SIDE_DIM = 1
_CUP_VEL_DIM = 3
_GRIPPER_RATIO_DIM = 1
_CONTACT_DIM = 2

class MoveCupTask(Task):
    """A Franka moves one cup to the left or right of another cup.

    The observation surface is the study's independent variable, so it is declared explicitly: the ``policy`` group
    (27 dims) is proprioception + gripper + cup pose + goal + side command, and the ``privileged`` group (6 dims) is
    cup velocity + gripper opening + per-jaw contact force. Dropping or adding a term is a config change, and the
    environment checks the declared dimensions against what it actually built.
    """

    def __init__(self, cfg: Any):
        """Builds the immutable spec from a task config.

        Args:
            cfg: A :class:`tasks.move_cup.cfg.MoveCupCfg` (or a subclass).
        """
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
                        name=POLICY_GROUP,
                        kind=ObservationKind.STATE,
                        dim=_ARM_DIM + _ARM_DIM + _GRIPPER_DIM + _SIDE_DIM,
                        terms=(
                            "joint_pos_rel",
                            "joint_vel_rel",
                            "gripper_joint_pos",
                            "side_command",
                        ),
                    ),
                    ObservationGroup(
                        name=PRIVILEGED_GROUP,
                        kind=ObservationKind.STATE,
                        dim=(
                            _CUP_POS_DIM + _CUP_QUAT_DIM + _CUP_VEL_DIM + _GOAL_POS_DIM + _GRIPPER_RATIO_DIM + _CONTACT_DIM
                        ),
                        terms=(
                            "cup_pos_in_base",
                            "cup_quat_in_base",
                            "cup_lin_vel",
                            "goal_pos_in_base",
                            "gripper_open_ratio",
                            "gripper_contact_forces",
                        ),
                    ),
                    *camera_groups(cfg),
                    *force_groups(cfg),
                ),
            ),
            action=ActionSpec(
                dim=_ARM_DIM + 1,
                kind="joint_position",
                arm_dim=_ARM_DIM,
                gripper_dim=1,
                gripper_closed_positive=False,
                scale=(0.5,) * _ARM_DIM + (1.0,),
                clip=1.0,
                closed_value=-1.0,
                open_value=1.0,
            ),
            success=SuccessSpec(
                kind="move_relative",
                side=cfg.placement_side,
                x_tolerance=cfg.success_x_tolerance,
                table_height_tolerance=cfg.success_table_height_tolerance,
                upright_threshold=cfg.success_upright_threshold,
                min_side_gap=cfg.success_min_side_gap,
                gripper_open_ratio=cfg.success_gripper_open_ratio,
                hold_s=cfg.episode.success_hold_s,
                max_object_speed=cfg.success_max_object_speed,
            ),
            metadata={
                "cup_colors": list(CUP_COLORS),
                "cup_base_xy": {name: list(xy) for name, xy in CUP_BASE_XY.items()},
                "cup_radius": CUP_RADIUS,
                "cup_height": CUP_HEIGHT,
                "table_height": TABLE_HEIGHT,
                "gripper_closed_q": cfg.gripper_closed_q,
                "gripper_open_q": cfg.gripper_open_q,
                "goal_gap": cfg.goal_gap,
                "control_dt": cfg.sim.dt * cfg.decimation,
                "episode_length_s": cfg.episode.length_s,
                # The camera views the task carries, in panel order. In the spec rather than only in the config dump
                # because a *dataset* keys off this manifest: a wrist-only collection and a wrist-and-scene one are two
                # different datasets, and `spec_hash` is what makes them distinguishable a year later.
                "camera_views": list(cfg.sensors.views),
                # ... and what this run states about each camera — the lens it is drawn through, where it stands and the
                # near plane it starts seeing from — for the same reason one step further out: a 200-degree wrist fisheye
                # beside a 58-degree scene pinhole, or a scene camera moved a metre, holds different pixels of the same
                # scene, so a dataset that could not tell them apart would train on one and describe the other. Read off
                # the config's own entries — the run-wide lens statement folded into each entry, then the entry's own
                # over it — because this module is pure and the resolved lens lives in the recording
                # (`docs/11-recording` §2).
                "camera_mounts": {
                    view: stated_mount(cfg.sensors, view) for view in cfg.sensors.views
                },
                # ... and what this run states about the *appearance* of the scene its frames are drawn from, for the
                # same reason: a collection whose key light wanders and whose cups are repainted per episode is a
                # different dataset from one drawn under a fixed light, and nothing else in the manifest says which it
                # was (docs/02-tasks section 10).
                "appearance": stated_appearance(cfg.appearance),
            },
        )

    def success_check(self, state: TaskState) -> SuccessCheck:
        """Judges one environment with the reference predicate.

        Args:
            state: Geometric state, including the resolved ``side_sign``.

        Returns:
            The check record.
        """
        return move_cup_success(self.spec.success, state, side_sign=state.side_sign)

    def metrics(self) -> Mapping[str, float]:
        """Returns the task's success thresholds, so a run record explains its own success rate.

        Returns:
            Metric name to value.
        """
        success = self.spec.success
        return {
            "Task/threshold_x_tolerance": success.x_tolerance,
            "Task/threshold_table_height_tolerance": success.table_height_tolerance,
            "Task/threshold_upright": success.upright_threshold,
            "Task/threshold_min_side_gap": success.min_side_gap,
            "Task/threshold_gripper_open_ratio": success.gripper_open_ratio,
            "Task/threshold_hold_s": success.hold_s,
        }
