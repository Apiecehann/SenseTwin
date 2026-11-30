"""The contract classes of a task spec, and the canonical manifest each of its two hashes is taken over.

:class:`TaskSpec` is the identity (task id, version, workflow, requires) plus the observation surface, the action
space (:class:`ActionSpec`) and the success semantics (:class:`SuccessSpec`); :func:`_canonical` makes an empty
sequence and a null one statement for the manifest builder. Pure stdlib and independent of any config object, so a run
directory and a checkpoint can key off it before anything is booted. :mod:`tasks.spec` is the face of this split.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from sensetwin.envs.spec_observation import CAMERA_GROUP, ObservationGroup, ObservationSpec
from sensetwin.envs.spec_statement import CAMERA_METADATA_KEYS


def _canonical(payload: Any) -> Any:
    """Returns a JSON-able value with the *shape of nothing* made uniform.

    Two runs that state nothing about the same field can still hand back different nothings — an empty tuple, an empty
    list, or ``None``; measured, a camera-free spec carries ``radial: None`` where a camera-carrying one carries
    ``radial: []`` — and a hash that told those apart would be hashing how a value was built rather than what it says.
    So an empty sequence and a null both become absent, recursively, which is the same rule at every depth.

    Args:
        payload: Any JSON-able value.

    Returns:
        The value, with empty sequences and ``None`` removed from any mapping.
    """
    if isinstance(payload, Mapping):
        return {
            key: _canonical(value)
            for key, value in payload.items()
            if value is not None and not (isinstance(value, (list, tuple)) and len(value) == 0)
        }
    if isinstance(payload, (list, tuple)):
        return [_canonical(value) for value in payload]
    return payload


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """Action space of a task.

    Attributes:
        dim: Total action dimension.
        kind: Action convention, e.g. ``"joint_position"``.
        arm_dim: Number of arm channels.
        gripper_dim: Number of gripper channels.
        gripper_closed_positive: Whether a positive gripper command closes the fingers. Recorded because the sign
            convention differs per robot and a silent sign error looks like a training failure.
        scale: Per-channel action scale applied by the action term.
        clip: Symmetric action clip, or ``None`` for no clipping.
        closed_value: Command value meaning "closed" for the gripper channels.
        open_value: Command value meaning "open" for the gripper channels.
    """

    dim: int
    kind: str = "joint_position"
    arm_dim: int = 7
    gripper_dim: int = 1
    gripper_closed_positive: bool = True
    scale: tuple[float, ...] = ()
    clip: float | None = 1.0
    closed_value: float = 1.0
    open_value: float = -1.0

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "dim": self.dim,
            "kind": self.kind,
            "arm_dim": self.arm_dim,
            "gripper_dim": self.gripper_dim,
            "gripper_closed_positive": self.gripper_closed_positive,
            "scale": list(self.scale),
            "clip": self.clip,
            "closed_value": self.closed_value,
            "open_value": self.open_value,
        }


@dataclass(frozen=True, slots=True)
class SuccessSpec:
    """Success semantics, kept deliberately separate from the training reward.

    Two families are modelled:

    * ``move_relative`` — place the object beside a *reference* object on a chosen side (the "move cup" task). The
      thresholds mirror the scripted ViTaForge reference implementation, field by field; see the notes per field for
      where we deliberately deviate.
    * ``place_absolute`` — place the object inside a fixed goal region (reserved for later tasks).

    Attributes:
        kind: ``"move_relative"`` or ``"place_absolute"``.
        side: Which side of the reference object to place on: ``"left"`` (+y), ``"right"`` (-y) or ``"random"``.
        x_tolerance: Maximum ``|target.x - reference.x|`` [m].
        table_height_tolerance: Maximum ``|target.z - reference.z|`` [m] — i.e. the object rests on the same surface.
        upright_threshold: Minimum ``dot(object_up, world_up)`` for the object to count as upright.
        min_side_gap: Minimum signed lateral gap [m] beyond the reference object. ``0.0`` reproduces the scripted
            reference exactly; the default here is larger so a training run cannot satisfy "moved" by nudging the
            object a millimetre sideways, which the scripted trajectory guaranteed by construction.
        gripper_open_ratio: Minimum gripper opening ratio at success — the object must have been released.
        hold_s: How long the predicate must hold before success is latched [s].
        max_object_speed: Maximum object speed for the success state to be considered stable [m/s].
        goal_region: Half-extents of an absolute goal box [m] (``place_absolute`` only).
        height_margin: Height above the target surface [m] (``place_absolute`` only).
        require_release: Whether the gripper must be open (``place_absolute`` only).
    """

    kind: str = "move_relative"
    side: str = "left"
    x_tolerance: float = 0.030
    table_height_tolerance: float = 0.010
    upright_threshold: float = 0.95
    min_side_gap: float = 0.050
    gripper_open_ratio: float = 0.90
    hold_s: float = 1.0
    max_object_speed: float = 0.05
    goal_region: tuple[float, ...] = ()
    height_margin: float = 0.02
    require_release: bool = True

    def side_sign(self) -> float:
        """Returns ``+1.0`` for ``left`` and ``-1.0`` for ``right`` [+1].

        Raises:
            ValueError: For ``"random"``, which is resolved per environment at reset time, or an unknown value.
        """
        if self.side == "left":
            return 1.0
        if self.side == "right":
            return -1.0
        raise ValueError(f"side={self.side!r} has no fixed sign; it is resolved per environment at reset")

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "kind": self.kind,
            "side": self.side,
            "x_tolerance": self.x_tolerance,
            "table_height_tolerance": self.table_height_tolerance,
            "upright_threshold": self.upright_threshold,
            "min_side_gap": self.min_side_gap,
            "gripper_open_ratio": self.gripper_open_ratio,
            "hold_s": self.hold_s,
            "max_object_speed": self.max_object_speed,
            "goal_region": list(self.goal_region),
            "height_margin": self.height_margin,
            "require_release": self.require_release,
        }


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Identity plus contract of a task.

    This is what a run directory, a checkpoint and a sweep planner key off: it is serializable, hashable, and
    independent of any config object.

    Attributes:
        task_id: Registered task id, e.g. ``"OSL-MoveCup-Franka-Warp-v0"``.
        version: Semantic version of the task. Bump when MDP or success semantics change.
        workflow: ``"manager"`` or ``"direct"``.
        description: One-line human description.
        tags: Free-form tags for filtering sweeps.
        requires: Capability strings needed to run at all, checked before boot.
        observations: The observation surface.
        action: The action space.
        success: The success semantics.
        metadata: Extra JSON-serializable task facts (scene constants, object layout, ...).
        observation_groups: Convenience accessor mirroring :attr:`observations`. Deprecated alias kept for callers
            that only care about groups.
    """

    task_id: str
    version: str = "0.1.0"
    workflow: str = "manager"
    description: str = ""
    tags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    observations: ObservationSpec = field(default_factory=ObservationSpec)
    action: ActionSpec = field(default_factory=lambda: ActionSpec(dim=0))
    success: SuccessSpec = field(default_factory=SuccessSpec)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def observation_groups(self) -> tuple[ObservationGroup, ...]:
        """Returns the declared observation groups."""
        return self.observations.groups

    def required_capabilities(self) -> tuple[str, ...]:
        """Returns capabilities required by the task itself and by its observation groups."""
        return tuple(sorted(set(self.requires) | set(self.observations.capabilities())))

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view of the whole spec."""
        return {
            "task_id": self.task_id,
            "version": self.version,
            "workflow": self.workflow,
            "description": self.description,
            "tags": list(self.tags),
            "requires": list(self.requires),
            "observations": self.observations.to_dict(),
            "action": self.action.to_dict(),
            "success": self.success.to_dict(),
            "metadata": dict(self.metadata),
        }

    def manifest_json(self) -> str:
        """Returns the spec as canonical (sorted-key) JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str)

    def _manifest(self, *, with_cameras: bool) -> str:
        """Returns the spec as canonical JSON, optionally without everything that describes its cameras.

        Args:
            with_cameras: Whether the camera half is part of the manifest.

        Returns:
            Canonical JSON.
        """
        payload = self.to_dict()
        if not with_cameras:
            observations = dict(payload["observations"])
            observations["groups"] = [
                group for group in observations["groups"] if group["name"] != CAMERA_GROUP
            ]
            payload["observations"] = observations
            metadata = {
                key: value
                for key, value in dict(payload["metadata"]).items()
                if key not in CAMERA_METADATA_KEYS
            }
            payload["metadata"] = _canonical(metadata)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    def spec_hash(self) -> str:
        """Returns a stable short hash of the spec, for dataset and checkpoint provenance."""
        return hashlib.sha256(self._manifest(with_cameras=True).encode("utf-8")).hexdigest()[:16]

    def geometry_hash(self) -> str:
        """Returns a stable short hash of the spec **without anything that describes its cameras** [-].

        The second hash exists for the two-step collect, and it is a *narrowing* rather than a second opinion. A
        state-only collection builds no camera, so it declares no camera group *and* states no view list or lens, while
        the drawing pass that renders its frames builds the task's cameras — one run made of two processes whose specs
        differ by exactly the camera half. `spec_hash` cannot let those two agree, by construction (measured:
        ``2f939025a9edb683`` state-only against ``c5e77f603ffab55c`` observed), so a replay of a camera-free recording is
        gated on this instead: the task, its version, the action space, the success threshold, the scene constants that
        are not cameras, and every observation group that is not pictures. Measured equal across the two steps on the
        move-cup task with a wrist camera observed (``cbacf7b4c42e32cb``), and it still moves when the episode length
        does.

        It is deliberately weaker than :meth:`spec_hash` and is not a substitute for it: two runs that agree here and
        disagree about their cameras observe different things, which is the whole point of the two-step split and is
        checked by name where a replay knows which views it drew (`tools/replay_render.py`).
        """
        return hashlib.sha256(self._manifest(with_cameras=False).encode("utf-8")).hexdigest()[:16]
