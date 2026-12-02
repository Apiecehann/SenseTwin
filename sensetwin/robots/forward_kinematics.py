"""Newton's own forward kinematics, evaluated on a **scratch** state.

An exported End-Effector action is a *target*: the tool pose that the commanded joint angles correspond to. That is not
the pose the arm reached - a position servo realises about a sixth of a commanded step at this stack's gains
(:func:`hardware.kinematics.servo_lead_factor`) - and it is not a quantity a controller exposes, so it has to be
computed. Two ways of computing it were rejected before this one:

* a second kinematic model of the robot in this repository, which would be a URDF parser and a second source of
  truth for the same geometry;
* writing the target joints into the live simulation state, reading the refreshed link poses and writing the measured
  values back, which is exact only if the write-back is, and which reaches into solver state on every control step of
  every recorded episode.

Newton's ``eval_fk`` takes the joint coordinates as an **argument** rather than reading them from the live state, so a
scratch ``State`` created by ``model.state()`` is enough and the physics never sees the query. Measured: evaluating FK
from the live coordinates into a scratch state reproduces ``ArticulationData.body_link_pose_w`` to float32, and
perturbing one joint coordinate moves exactly the bodies below it.

Everything here stays on the device. The scratch coordinates are refreshed from the live state and the targets are
scattered into them with torch indexing, so a query costs no host synchronisation at all - which is what makes it
affordable once per *control step* rather than once per episode.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

__all__ = ["ForwardKinematics"]

_MATCH_ATOL = 1e-4
"""Tolerance the bound body rows are identified with [-].

The link poses are compared against the simulator's own, so this only has to be tighter than the gap between two
bodies' poses in the same scene - millimetres at the closest, and typically tens of them.
"""


class ForwardKinematics:
    """Evaluates tool poses from joint positions, on a scratch Newton state.

    Args:
        model: Newton model.
        live: The simulation's live state, read for every coordinate the targets do not set.
        scratch: A scratch state of the same model; the only thing FK writes into.
        columns: ``(num_envs, num_joints)`` model-wide ``joint_q`` indices of the arm joints, in target order.
        env_starts: ``(num_envs,)`` first model body row of each environment's articulation.
        tool_rows: ``(num_arms, num_tool_bodies)`` model-local body rows averaged for each arm's tool position.
        orientation_rows: ``(num_arms,)`` model-local body row whose orientation each arm's tool orientation is.
    """

    def __init__(
        self,
        model: Any,
        live: Any,
        scratch: Any,
        columns: torch.Tensor,
        env_starts: torch.Tensor,
        tool_rows: torch.Tensor,
        orientation_rows: torch.Tensor,
        tool_offset_m: float,
        tool_local_offset: Sequence[float] = (0.,0.,0.),
    ) -> None:
        self._model = model
        self._live = live
        self._scratch = scratch
        self._columns = columns
        self._env_starts = env_starts
        self._tool_rows = tool_rows
        self._orientation_rows = orientation_rows
        self.tool_offset_m = float(tool_offset_m)
        self.tool_local_offset=tuple(tool_local_offset)
        """Distance between the tool point and the hand body at bind time [m].

        Measured rather than declared, and worth publishing because the two are not the same point: the tool point is
        the midpoint of the finger link origins and the hand body sits above it, **0.0584 m** on this Franka
        (:data:`hardware.robots.franka.FRANKA_FINGER_MIDPOINT_HAND_Z`). A dataset that recorded the hand body where
        it meant the tool would be offset by that much along the approach axis in every pose.
        """
        self.queries = 0
        """FK evaluations since the bind [-]; the cost of recording, as a count rather than a claim."""

    @classmethod
    def bind(
        cls,
        robot: Any,
        *,
        joint_names: Sequence[str],
        tool_bodies: Sequence[str],
        orientation_body: str,
        tool_local_offset: Sequence[float] = (0.,0.,0.),
    ) -> "ForwardKinematics":
        """Binds a forward-kinematics evaluator to a built articulation.

        Args:
            robot: The articulation asset, already inside a built scene.
            joint_names: Joint names whose coordinates the targets set, in target order. One arm's joints for a
                single-arm robot; for a two-armed robot, bind once per arm and pass the arm's own names.
            tool_bodies: Body names whose link origins are averaged to make the tool point.
            orientation_body: Body name whose orientation is the tool's.

        Returns:
            The evaluator.

        Raises:
            RuntimeError: If the simulator's link poses cannot be matched to model body rows, which means the scratch
                state is not describing the same scene as the asset.
        """
        try:
            import newton
            import warp as wp
            from isaaclab_newton.physics.newton_manager import NewtonManager
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(f"forward kinematics needs the simulator stack: {exc}") from exc

        model = NewtonManager.get_model()
        live = NewtonManager.get_state_0()
        scratch = model.state()
        wp.copy(scratch.joint_q, live.joint_q)
        wp.copy(scratch.joint_qd, live.joint_qd)
        newton.eval_fk(model, scratch.joint_q, scratch.joint_qd, scratch)
        wp.synchronize()

        poses = wp.to_torch(scratch.body_q).detach().clone()  # (body_count, 7)
        reference = robot.data.body_link_pose_w.torch.detach()  # (num_envs, num_bodies, 7)
        num_envs, num_bodies = int(reference.shape[0]), int(reference.shape[1])
        env_starts, best = _match_rows(poses, reference, num_bodies)

        view = robot.root_view
        body_names = list(view.body_names)
        for name in (*tool_bodies, orientation_body):
            if name not in body_names:
                raise RuntimeError(f"body {name!r} is not on this articulation; it has {body_names}")
        tool_rows = torch.tensor([[body_names.index(name) for name in tool_bodies]], dtype=torch.int64, device=poses.device)

        labels = list(view.joint_labels)
        model_labels = list(model.joint_label)
        q_start = model.joint_q_start.numpy()
        columns = torch.empty((num_envs, len(joint_names)), dtype=torch.int64, device=poses.device)
        for env in range(num_envs):
            for slot, name in enumerate(joint_names):
                label = next((lab for lab in labels if lab.endswith("/" + name)), None)
                if label is None:
                    raise RuntimeError(f"joint {name!r} is not on this articulation; it has {labels}")
                wanted = label.replace("env_0", f"env_{env}")
                if wanted not in model_labels:
                    raise RuntimeError(
                        f"the model has no joint labelled {wanted!r}; the scratch state describes a different scene"
                    )
                columns[env, slot] = int(q_start[model_labels.index(wanted)])

        hand = poses[env_starts[0] + body_names.index(orientation_body), :3]
        point = _offset_points(poses[env_starts[0] + tool_rows[0]],tool_local_offset).mean(dim=0)
        return cls(
            model=model,
            live=live,
            scratch=scratch,
            columns=columns,
            env_starts=env_starts,
            tool_rows=tool_rows,
            orientation_rows=torch.tensor(
                [body_names.index(orientation_body)], dtype=torch.int64, device=poses.device
            ),
            tool_offset_m=float((point - hand).norm()),
            tool_local_offset=tool_local_offset,
        )

    @property
    def num_envs(self) -> int:
        """Environments the evaluator is bound to [-]. """
        return int(self._columns.shape[0])

    def evaluate(self, targets: torch.Tensor) -> torch.Tensor:
        """Evaluates the tool pose of the commanded joint positions.

        Args:
            targets: ``(num_envs, num_joints)`` commanded joint positions [rad], in the order
                :meth:`bind` was given.

        Returns:
            ``(num_envs, num_arms, 7)`` tool poses in the scene frame, position then ``(x, y, z, w)`` quaternion.
            Device-resident: the caller decides when to bring them to the host.

        Raises:
            RuntimeError: If the target shape does not match the bound joint set.
        """
        import newton
        import warp as wp

        if targets.shape != self._columns.shape:
            raise RuntimeError(
                f"forward kinematics was bound to {tuple(self._columns.shape)} joint targets, got {tuple(targets.shape)}"
            )
        coordinates = wp.to_torch(self._scratch.joint_q)
        coordinates.copy_(wp.to_torch(self._live.joint_q))
        coordinates[self._columns.reshape(-1)] = targets.reshape(-1).to(
            dtype=coordinates.dtype, device=coordinates.device
        )
        newton.eval_fk(self._model, self._scratch.joint_q, self._scratch.joint_qd, self._scratch)
        self.queries += 1

        bodies = wp.to_torch(self._scratch.body_q)
        rows = self._env_starts[:, None, None] + self._tool_rows[None, :, :]  # (envs, arms, tool bodies)
        position = _offset_points(bodies[rows],self.tool_local_offset).mean(dim=2)  # (envs, arms, 3)
        rotation = bodies[self._env_starts[:, None] + self._orientation_rows[None, :]][..., 3:7]
        return torch.cat([position, rotation], dim=-1)

    def evaluate_numpy(self, targets: torch.Tensor) -> np.ndarray:
        """Evaluates the tool pose and returns it on the host.

        Args:
            targets: ``(num_envs, num_joints)`` commanded joint positions [rad].

        Returns:
            ``(num_envs, num_arms, 7)`` float32 tool poses in the scene frame.
        """
        return self.evaluate(targets).detach().to("cpu").numpy().astype(np.float32)


def _match_rows(poses: torch.Tensor, reference: torch.Tensor, num_bodies: int) -> tuple[torch.Tensor, float]:
    """Finds each environment's first body row in the model-wide body buffer.

    Matching by *value* against the simulator's own link poses rather than by arithmetic on offsets: the model-wide
    layout follows from how the scene builder ordered every world's bodies and articulations, which is a fact about the
    builder, whereas the poses are a fact about the scene that was actually built. The worst match error is returned so
    a caller can see how close the identification was rather than being told it succeeded.

    Args:
        poses: ``(body_count, 7)`` model-wide body transforms from the scratch FK.
        reference: ``(num_envs, num_bodies, 7)`` the articulation's own link poses.
        num_bodies: Bodies per environment.

    Returns:
        ``(num_envs,)`` first row of each environment, and the worst absolute error of the match [-].

    Raises:
        RuntimeError: If no contiguous run of rows reproduces an environment's poses.
    """
    num_envs = int(reference.shape[0])
    starts = torch.empty((num_envs,), dtype=torch.int64, device=poses.device)
    worst = 0.0
    for env in range(num_envs):
        window = reference[env]
        best_error, best_start = None, None
        for start in range(int(poses.shape[0]) - num_bodies + 1):
            error = float((poses[start : start + num_bodies] - window).abs().max())
            if best_error is None or error < best_error:
                best_error, best_start = error, start
            if error <= _MATCH_ATOL:
                break
        if best_start is None or best_error is None or best_error > _MATCH_ATOL:
            raise RuntimeError(
                f"no run of {num_bodies} model body rows reproduces environment {env}'s link poses "
                f"(closest is row {best_start} at {best_error:.6f}); the scratch state is not describing this scene"
            )
        starts[env] = best_start
        worst = max(worst, best_error)
    return starts, worst


def _offset_points(poses, offset):
    """Apply a body-local tool offset to xyzw link poses (docs/10-export §6a)."""
    delta=torch.as_tensor(offset,device=poses.device,dtype=poses.dtype).expand_as(poses[...,:3])
    v=poses[...,3:6]
    twice=2*torch.cross(v,delta,dim=-1)
    return poses[...,:3]+delta+poses[...,6:7]*twice+torch.cross(v,twice,dim=-1)
