"""Shared contracts for multi-stage workbench tasks (docs/02-tasks §14)."""

from dataclasses import dataclass
import torch
import warp as wp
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


@dataclass(frozen=True)
class Conditions:
    values: dict[str, bool]

    @property
    def success(self):
        return all(self.values.values())

    def failed_conditions(self):
        return tuple(name for name, passed in self.values.items() if not passed)

    def to_dict(self):
        return {
            **self.values,
            "success": self.success,
            "failed_conditions": list(self.failed_conditions()),
        }


def finish_when_held(env, out, good):
    env._hold_torch.copy_(torch.where(good, env._hold_torch + 1, 0))
    env._step_count_torch.add_(1)
    passed = env._hold_torch >= env.cfg.episode.success_hold_steps(
        env.cfg.sim.dt * env.cfg.decimation
    )
    first = passed & (env._first_success_torch < 0)
    env._first_success_torch[first] = env._step_count_torch[first]
    wp.to_torch(out).reshape(-1).copy_(passed)


def workbench_spec(cfg, *, state_dim, state_terms, success_kind, objects, extra=None):
    return TaskSpec(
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
                    dim=state_dim,
                    terms=tuple(state_terms),
                ),
                *camera_groups(cfg),
                    *force_groups(cfg),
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
            kind=success_kind,
            hold_s=cfg.episode.success_hold_s,
            max_object_speed=cfg.success_max_object_speed,
        ),
        metadata={
            "objects": list(objects),
            "robot": cfg.robot,
            "scenery": cfg.scenery,
            "gripper_closed_q": cfg.gripper_closed_q,
            "gripper_open_q": cfg.gripper_open_q,
            "control_dt": cfg.sim.dt * cfg.decimation,
            "episode_length_s": cfg.episode.length_s,
            "goal_gap": cfg.goal_gap,
            "place_z_offset": cfg.place_z_offset,
            "camera_views": list(cfg.sensors.views),
            "camera_mounts": {
                v: stated_mount(cfg.sensors, v) for v in cfg.sensors.views
            },
            "appearance": stated_appearance(cfg.appearance),
            **(extra or {}),
        },
    )
