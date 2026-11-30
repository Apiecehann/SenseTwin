"""The task contract: an abstract class plus the pure records its evaluation produces.

**Pure module** — stdlib only. The geometric predicate and the evaluation records live here so they can be unit
tested on any machine, with no simulator and no GPU. The warp kernels in :mod:`tasks.mdp` implement the *same*
predicate on device; a parity test compares the two, exactly as upstream recommends for migrated terms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, Sequence

from sensetwin.envs.spec import TaskSpec

__all__ = ["EvaluationResult", "SuccessCheck", "Task", "TaskState", "up_z_from_quat"]


def up_z_from_quat(quat_xyzw: Sequence[float]) -> float:
    """Returns the z component of the object's local +z axis expressed in the world frame.

    This is ``dot(R(q) @ [0, 0, 1], [0, 0, 1])``, i.e. the "upright score" of the reference implementation. For a
    unit quaternion ``(x, y, z, w)`` the third column of the rotation matrix reduces to ``1 - 2 (x^2 + y^2)``.

    Args:
        quat_xyzw: Orientation as ``(x, y, z, w)``.

    Returns:
        The upright score in ``[-1, 1]`` [1].
    """
    x, y, _z, _w = quat_xyzw
    return 1.0 - 2.0 * (x * x + y * y)


@dataclass(frozen=True, slots=True)
class TaskState:
    """Per-environment geometric state needed to judge a task.

    Deliberately minimal and simulator-free: sequences of floats, not tensors, so the predicate is testable anywhere.

    Attributes:
        target_pos: Position of the object being moved [m], shape ``(3,)``.
        target_quat: Orientation of the object being moved ``(x, y, z, w)``.
        target_lin_vel: Linear velocity of the object being moved [m/s], shape ``(3,)``.
        reference_pos: Position of the object the target is placed relative to [m], shape ``(3,)``.
        gripper_open_ratio: Gripper opening in ``[0, 1]``, where ``1`` is fully open.
        task_values: Measured task-specific counts, angles and speeds (docs/02-tasks §14.7).
        side_sign: Resolved placement command: ``+1`` for the ``+y`` side, ``-1`` for ``-y``.
    """

    target_pos: Sequence[float]
    target_quat: Sequence[float]
    reference_pos: Sequence[float]
    gripper_open_ratio: float = 1.0
    target_lin_vel: Sequence[float] = (0.0, 0.0, 0.0)
    side_sign: float = 1.0
    task_values: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SuccessCheck:
    """Every condition of a success judgement, plus the measurement behind it.

    Mirrors the ``success_checks`` dictionary the reference implementation records per episode, so evaluation output
    stays comparable across the two frameworks. Predicate thresholds come from
    :class:`~tasks.spec.SuccessSpec`.

    Attributes:
        on_table_ok: Object rests at the same height as the reference object.
        table_height_error: ``|target.z - reference.z|`` [m].
        upright_ok: Object is upright.
        upright_score: ``dot(object_up, world_up)`` [1].
        on_selected_side_ok: Object is on the requested side of the reference object.
        side_gap: Signed lateral gap toward the requested side [m].
        x_ok: Object is aligned with the reference object along x.
        x_error: ``|target.x - reference.x|`` [m].
        gripper_open_ok: Object has been released.
        gripper_open_ratio: Measured gripper opening in ``[0, 1]``.
        stable_ok: Object is slow enough to count as settled.
        speed: Object linear speed [m/s].
    """

    on_table_ok: bool
    table_height_error: float
    upright_ok: bool
    upright_score: float
    on_selected_side_ok: bool
    side_gap: float
    x_ok: bool
    x_error: float
    gripper_open_ok: bool
    gripper_open_ratio: float
    stable_ok: bool
    speed: float

    @property
    def success(self) -> bool:
        """Whether every condition holds."""
        return (
            self.on_table_ok
            and self.upright_ok
            and self.on_selected_side_ok
            and self.x_ok
            and self.gripper_open_ok
            and self.stable_ok
        )

    def failed_conditions(self) -> tuple[str, ...]:
        """Returns the names of the conditions that did not hold."""
        pairs = (
            ("on_table", self.on_table_ok),
            ("upright", self.upright_ok),
            ("on_selected_side", self.on_selected_side_ok),
            ("x_alignment", self.x_ok),
            ("gripper_open", self.gripper_open_ok),
            ("stable", self.stable_ok),
        )
        return tuple(name for name, ok in pairs if not ok)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view, matching the reference implementation's key names."""
        return {
            "target_on_table_ok": self.on_table_ok,
            "target_table_height_error": self.table_height_error,
            "target_upright_ok": self.upright_ok,
            "success_target_upright_score": self.upright_score,
            "target_on_selected_side_ok": self.on_selected_side_ok,
            "signed_y_gap": self.side_gap,
            "target_x_ok": self.x_ok,
            "target_x_error": self.x_error,
            "gripper_open_ok": self.gripper_open_ok,
            "gripper_open_percentage": self.gripper_open_ratio,
            "stable_ok": self.stable_ok,
            "target_speed": self.speed,
            "success": self.success,
            "failed_conditions": list(self.failed_conditions()),
        }


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Outcome of evaluating a batch of environments.

    Attributes:
        per_env_success: Whether each environment met the success predicate.
        first_success_step: Step index at which each environment first latched success, or ``-1``.
        outcomes: Per-environment outcome label, one of ``"success"``, ``"timeout"``, ``"dropped"``.
        checks: Optional per-environment :class:`SuccessCheck` detail for the environments that were inspected.
    """

    per_env_success: tuple[bool, ...]
    first_success_step: tuple[int, ...] = ()
    outcomes: tuple[str, ...] = ()
    checks: tuple[SuccessCheck, ...] = ()

    @property
    def num_envs(self) -> int:
        """Number of environments evaluated."""
        return len(self.per_env_success)

    @property
    def success_rate(self) -> float:
        """Fraction of environments that succeeded."""
        if not self.per_env_success:
            return 0.0
        return sum(1 for ok in self.per_env_success if ok) / len(self.per_env_success)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "num_envs": self.num_envs,
            "success_rate": self.success_rate,
            "per_env_success": list(self.per_env_success),
            "first_success_step": list(self.first_success_step),
            "outcomes": list(self.outcomes),
        }


class Task(ABC):
    """Abstract task.

    A task declares *what it is* (identity, observation surface, action space, success semantics) and how to judge an
    episode. It knows nothing about stepping the simulator: :class:`tasks.env.TaskEnv` binds an instance of this
    class to a warp-first environment and drives the kernels.

    Subclasses must define :attr:`spec` and :meth:`success_check`.
    """

    spec: ClassVar[TaskSpec]

    @abstractmethod
    def success_check(self, state: TaskState) -> SuccessCheck:
        """Judges one environment.

        Args:
            state: Geometric state of that environment.

        Returns:
            The check record, including the measurement behind every condition.
        """

    def evaluate(self, states: Sequence[TaskState], *, first_success_step: Sequence[int] = ()) -> EvaluationResult:
        """Judges a batch of environments.

        Args:
            states: One :class:`TaskState` per environment.
            first_success_step: Optional latch step per environment, ``-1`` where success never occurred.

        Returns:
            The aggregated evaluation result.
        """
        checks = tuple(self.success_check(state) for state in states)
        per_env = tuple(check.success for check in checks)
        steps = tuple(first_success_step) if first_success_step else tuple(-1 for _ in checks)
        outcomes = tuple("success" if ok else "timeout" for ok in per_env)
        return EvaluationResult(
            per_env_success=per_env, first_success_step=steps, outcomes=outcomes, checks=checks
        )

    def metrics(self) -> Mapping[str, float]:
        """Returns task-level metrics for the logger, computed after the rollout.

        Returns:
            Metric name to value. Empty by default.
        """
        return {}

    def reset_hook(self, *, env_mask: Any) -> None:
        """Optional mask-based reset hook.

        Args:
            env_mask: Boolean device mask over environments. Unused by default.
        """
        return None

    def record_spec(self) -> Mapping[str, Any]:
        """Returns the task spec for the run directory.

        Returns:
            The spec as a JSON-serializable mapping, including its hash.
        """
        record = dict(self.spec.to_dict())
        record["spec_hash"] = self.spec.spec_hash()
        return record
