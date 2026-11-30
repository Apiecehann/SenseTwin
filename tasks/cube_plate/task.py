"""The cube-in-plate task: identity, declared observation surface, and the success predicate.

Pure module — no simulator, no torch, no warp. The task object is what a run directory records, what a sweep planner
prices, and what the parity test uses as the reference for the device-side kernel.

**The observation surface is deliberately the cup family's, dimension for dimension** (27 + 6, plus the camera group when
a run observes one): proprioception, the object's pose, the goal point, and a one-scalar command saying which side the
goal is on. An observation-scaling study compares surfaces, so two tasks that differ in *what is being manipulated* but
not in *what the policy is told* are two experiments the same ladder can be read across; a task that padded its surface
with the second object's pose would be measuring its own scene rather than the surface.
"""

from __future__ import annotations

from typing import Any, Mapping

from tasks.cube_plate.assets import (
    CUBE_HALF_HEIGHT,
    OBJECT_NAMES,
    PLATE_OFFSET_Y,
    PLATE_RADIUS,
    PLATE_DENSITY,
    PLATE_THICKNESS,
    cube_half_height,
    place_z_offset,
    plate_origin_to_top,
    plate_top_height,
    plate_usable_radius,
)
from tasks.cube_plate.success import PlaceCheck, place_on_plate_success
from tasks.kit import CUBE_SIDE, TABLE_HEIGHT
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
from tasks.interfaces import Task, TaskState

__all__ = ["POLICY_GROUP", "PRIVILEGED_GROUP", "CubePlateTask"]

POLICY_GROUP = "policy"
PRIVILEGED_GROUP = "privileged"

_ARM_DIM = 7
_GRIPPER_DIM = 2
_OBJECT_POS_DIM = 3
_OBJECT_QUAT_DIM = 4
_GOAL_POS_DIM = 3
_SIDE_DIM = 1
_OBJECT_VEL_DIM = 3
_GRIPPER_RATIO_DIM = 1
_CONTACT_DIM = 2


class CubePlateTask(Task):
    """A Franka picks one cube off the centre of the table and puts it on the plate beside it.

    The ``policy`` group (27 dims) is proprioception + gripper + **cube** pose + goal + side command; the ``privileged``
    group (6 dims) is the cube's velocity + gripper opening + per-jaw contact force. The goal the policy is handed is the
    point the cube's *origin* should occupy once it is on the plate — not the plate's pose — because that is the thing a
    controller has to reach; see :func:`tasks.cube_plate.success.plate_goal_position`.
    """

    def __init__(self, cfg: Any):
        """Builds the immutable spec from a task config.

        Args:
            cfg: A :class:`tasks.cube_plate.cfg.CubePlateCfg` (or a subclass).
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
                            _OBJECT_POS_DIM
                            + _OBJECT_QUAT_DIM
                            + _OBJECT_VEL_DIM
                            + _GOAL_POS_DIM
                            + _GRIPPER_RATIO_DIM
                            + _CONTACT_DIM
                        ),
                        terms=(
                            "cube_pos_in_base",
                            "cube_quat_in_base",
                            "cube_lin_vel",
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
                kind="place_absolute",
                # For this kind ``side`` records the *command* the episode was run under rather than a condition of
                # success: the plate's side is drawn at reset and the observation carries it, while the predicate is
                # symmetric about the cube. It is serialized because the task's episodes are not — "place it on the
                # plate on the left" and "on the plate on the right" are two samples of one task, and the spec says
                # which of the two a fixed-side evaluation is.
                side=cfg.placement_side,
                goal_region=(plate_usable_radius(),),
                height_margin=cfg.success_height_margin,
                upright_threshold=cfg.success_upright_threshold,
                gripper_open_ratio=cfg.success_gripper_open_ratio,
                hold_s=cfg.episode.success_hold_s,
                max_object_speed=cfg.success_max_object_speed,
            ),
            metadata={
                "objects": list(OBJECT_NAMES),
                "cube_side": CUBE_SIDE,
                "cube_half_height": cube_half_height(),
                "plate_radius": PLATE_RADIUS,
                "plate_thickness": PLATE_THICKNESS,
                "plate_usable_radius": plate_usable_radius(),
                "plate_offset_y": PLATE_OFFSET_Y,
                "plate_density": PLATE_DENSITY,
                "plate_top_height": plate_top_height(),
                "table_height": TABLE_HEIGHT,
                "gripper_closed_q": cfg.gripper_closed_q,
                "gripper_open_q": cfg.gripper_open_q,
                "place_z_offset": place_z_offset(),
                "goal_gap": cfg.goal_gap,
                "control_dt": cfg.sim.dt * cfg.decimation,
                "episode_length_s": cfg.episode.length_s,
                # The camera views this task carries, in panel order, and what the run states about each view's camera
                # — its lens and where it stands. In the spec rather than only in the config dump because a *dataset*
                # keys off this: a wrist-only collection and a wrist-and-scene one are two different datasets, and
                # `spec_hash` is what makes them distinguishable a year later (`docs/11-recording` §2).
                "camera_views": list(cfg.sensors.views),
                "camera_mounts": {view: stated_mount(cfg.sensors, view) for view in cfg.sensors.views},
                # ... and the scene's appearance, for the same reason: a collection whose lighting moves and whose plate
                # is repainted per episode is a different dataset (`docs/02-tasks` §10).
                "appearance": stated_appearance(cfg.appearance),
            },
        )

    def success_check(self, state: TaskState) -> PlaceCheck:
        """Judges one environment with the reference predicate.

        Args:
            state: Geometric state, with ``reference_pos`` at the plate's own origin.

        Returns:
            The check record.
        """
        return place_on_plate_success(
            self.spec.success,
            state,
            inside_radius=plate_usable_radius(),
            plate_top=plate_origin_to_top(),
            object_half_height=CUBE_HALF_HEIGHT,
        )

    def metrics(self) -> Mapping[str, float]:
        """Returns the task's success thresholds, so a run record explains its own success rate.

        Returns:
            Metric name to value.
        """
        success = self.spec.success
        return {
            "Task/threshold_inside_radius": plate_usable_radius(),
            "Task/threshold_height_margin": success.height_margin,
            "Task/threshold_upright": success.upright_threshold,
            "Task/threshold_gripper_open_ratio": success.gripper_open_ratio,
            "Task/threshold_hold_s": success.hold_s,
        }
