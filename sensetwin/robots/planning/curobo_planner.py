"""Module 04 — H3: motion planning. cuRobo-backed kinematics and inverse kinematics.

This is the layer that turns a **Cartesian goal** ("put the end effector here") into the **joint targets** the task's
action space accepts. It is a thin adapter on purpose: cuRobo is the maintained implementation and everything here
exists to (a) keep it behind the :mod:`deps` seam, (b) hand back plain tensors instead of cuRobo's own types, and
(c) make the two questions the rest of the framework actually asks cheap to ask — *where is the tool?* and *can the
arm reach that pose at all?*

Why this is not the per-step controller
--------------------------------------
cuRobo's IK costs **7.6 ms** for a 7-DoF Franka at 24 seeds (steady state, measured — see
``tools/diag_curobo_ik.py``), against a control period of 8.3 ms at the task's 120 Hz. It therefore cannot sit in the
inner loop; :func:`hardware.kinematics.solve_position_step` stays the servo. What cuRobo adds is the thing the servo
structurally cannot do: a joint-limit-aware global search that either finds a configuration or reports that none
exists. Use it per *waypoint*, not per tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

__all__ = [
    "CUROBO_ROBOT",
    "CUROBO_TOOL_FRAME",
    "DEFAULT_NUM_SEEDS",
    "ORIENTATION_TOLERANCE",
    "POSITION_TOLERANCE",
    "CuRoboPlanner",
    "IkSolution",
    "LinkPose",
]

#: Which robot config to load from cuRobo's bundled content. The vendored Franka URDF is the same arm the sim loads,
#: which is the whole reason the planner can be trusted to agree with the simulator about pose.
CUROBO_ROBOT = "franka"

#: cuRobo's tool frame for that config. **Not** the point this project's scripted controller controls: cuRobo models
#: ``panda_hand`` (the hand base) while the grasp happens between the fingers. The two differ by a fixed offset while
#: the fingers are locked, so a caller that wants the finger midpoint must translate. Kept as an explicit constant so
#: the mismatch is visible rather than buried in a transform.
CUROBO_TOOL_FRAME = "panda_hand"

#: Seeds evaluated per solve. 16 is cuRobo's own guidance for a single-tool problem; 24 costs little more and covers
#: the awkward wrist configurations a top-down grasp produces.
DEFAULT_NUM_SEEDS = 24

#: Position tolerance for a solve to count as successful [m], and the orientation tolerance [rad]. These are
#: *convergence* tolerances, not accuracy claims: a solved pose is returned to ~1e-7 m in practice.
POSITION_TOLERANCE = 5.0e-3
ORIENTATION_TOLERANCE = 5.0e-2


@dataclass(frozen=True, slots=True)
class LinkPose:
    """A tool-frame pose in the robot base frame.

    Attributes:
        position: ``(3,)`` xyz [m].
        quaternion: ``(4,)`` **wxyz** — cuRobo's convention, and *not* the xyzw ordering Isaac Lab USD/``write_*``
            APIs use. The ordering is called out here because getting it wrong is silent: the arm simply aims
            somewhere else.
    """

    position: torch.Tensor
    quaternion: torch.Tensor

    def as_list(self) -> tuple[list[float], list[float]]:
        """Returns the pose as plain Python lists, for logging and config files."""
        return self.position.tolist(), self.quaternion.tolist()


@dataclass(frozen=True, slots=True)
class IkSolution:
    """The outcome of one inverse-kinematics query.

    Attributes:
        success: Whether the solver both converged and satisfied its constraints. An unreachable goal returns
            ``False`` with a large :attr:`position_error` rather than raising; that is the point of asking.
        q: ``(dof,)`` arm joint target, or ``None`` when :attr:`success` is False.
        position_error: Achieved Cartesian position error [m]. Meaningful even on failure — it is the distance to the
            closest configuration the solver could find.
        rotation_error: Achieved orientation error [rad].
        solve_time: Wall time for the solve [s]. The first solve in a process also pays for cuda.core kernel
            compilation (seconds), so this is only comparable after :meth:`CuRoboPlanner.warm_up`.
    """

    success: bool
    q: torch.Tensor | None
    position_error: float
    rotation_error: float
    solve_time: float


class CuRoboPlanner:
    """cuRobo forward and inverse kinematics for one robot.

    Construction loads a URDF and builds the CUDA robot model, so it is deliberately a **one-per-process** object:
    build it once, then call :meth:`forward_kinematics` / :meth:`solve_pose` repeatedly.

    The first :meth:`solve_pose` additionally triggers runtime compilation of cuRobo's kernels and costs seconds
    (3.1 s measured). :meth:`warm_up` pays that up front so a later solve's timing is meaningful.

    Only cuRobo's curated public modules are touched, via :mod:`deps`. ``curobo._src`` is private and renamed
    wholesale in 0.8; depending on it would mean depending on names with no stability promise.
    """

    def __init__(
        self,
        robot: str = CUROBO_ROBOT,
        *,
        num_seeds: int = DEFAULT_NUM_SEEDS,
        position_tolerance: float = POSITION_TOLERANCE,
        orientation_tolerance: float = ORIENTATION_TOLERANCE,
        use_cuda_graph: bool = True,
    ) -> None:
        """Builds the solver. Expensive (URDF parse + CUDA model build), so build once.

        Args:
            robot: Name of a robot config bundled with cuRobo (``"franka"``).
            num_seeds: Initial seeds evaluated per solve.
            position_tolerance: Position tolerance [m] at which a solve counts as converged.
            orientation_tolerance: Orientation tolerance [rad].
            use_cuda_graph: Capture the solver's rollouts into a CUDA graph. Left on because this is what makes the
                7.6 ms steady state possible; turn it off only to debug a capture failure, at roughly 5x the cost.
        """
        from sensetwin.sim.backends import InverseKinematics, InverseKinematicsCfg, get_robot_path

        yaml_path = get_robot_path(robot)
        if not yaml_path.exists():
            raise FileNotFoundError(f"cuRobo has no robot config for {robot!r} at {yaml_path}")

        self._robot = robot
        self._config = InverseKinematicsCfg.create(
            robot=str(yaml_path),
            num_seeds=num_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            use_cuda_graph=use_cuda_graph,
        )
        self._solver = InverseKinematics(self._config)

        #: The frame :meth:`forward_kinematics` and :meth:`solve_pose` resolve to, unless a caller overrides it.
        self._tool_frame = (
            CUROBO_TOOL_FRAME
            if CUROBO_TOOL_FRAME in self._solver.tool_frames
            else self._solver.tool_frames[0]
        )
        self._device = self._solver.device_cfg.device

    # ------------------------------------------------------------------ identity

    @property
    def robot(self) -> str:
        """The cuRobo robot config name this planner was built from."""
        return self._robot

    @property
    def joint_names(self) -> tuple[str, ...]:
        """The actuated arm joint names, in the order :attr:`default_joint_position` and solutions are expressed."""
        return tuple(self._solver.joint_names)

    @property
    def dof(self) -> int:
        """Number of actuated arm joints (7 for a Franka; the fingers are locked, not modelled)."""
        return int(self._solver.action_dim)

    @property
    def tool_frame(self) -> str:
        """The frame tool poses are expressed in."""
        return self._tool_frame

    @property
    def tool_frames(self) -> tuple[str, ...]:
        """Every tool frame the underlying solver tracks, for callers that need more than one."""
        return tuple(self._solver.tool_frames)

    @property
    def default_joint_position(self) -> torch.Tensor:
        """``(dof,)`` the configuration cuRobo treats as nominal, and the default solve seed."""
        return self._solver.default_joint_position.detach().reshape(-1).clone()

    @property
    def num_seeds(self) -> int:
        """Initial seeds evaluated per solve. Bounds how strong a ``False`` from :meth:`is_reachable` is."""
        return int(self._config.num_seeds)

    @property
    def position_tolerance(self) -> float:
        """Position tolerance [m] at which a solve counts as converged."""
        return float(self._config.position_tolerance)

    @property
    def orientation_tolerance(self) -> float:
        """Orientation tolerance [rad] at which a solve counts as converged."""
        return float(self._config.orientation_tolerance)

    @property
    def joint_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(lower, upper)``, each ``(dof,)``, from the loaded URDF."""
        limits = self._solver.kinematics.config.kinematics_config.joint_limits.position
        return limits[0].detach().reshape(-1).clone(), limits[1].detach().reshape(-1).clone()

    # ------------------------------------------------------------------ kinematics

    def forward_kinematics(self, q: Sequence[float] | torch.Tensor, tool_frame: str | None = None) -> LinkPose:
        """Computes the tool-frame pose for one arm configuration.

        Args:
            q: ``(dof,)`` arm joint positions [rad]. A wrong length is a caller bug, not a runtime condition, so it
                raises rather than clipping.
            tool_frame: Frame to resolve. Defaults to :attr:`tool_frame`.

        Returns:
            The pose of ``tool_frame`` in the robot base frame.

        Raises:
            ValueError: If ``q`` does not have :attr:`dof` elements.
        """
        from sensetwin.sim.backends import JointState

        q_tensor = self._as_joint_tensor(q)
        state = self._solver.compute_kinematics(
            JointState.from_position(q_tensor, joint_names=list(self.joint_names))
        )
        pose = state.tool_poses.get_link_pose(tool_frame or self._tool_frame)
        return LinkPose(
            position=pose.position.detach().reshape(-1).clone(),
            quaternion=pose.quaternion.detach().reshape(-1).clone(),
        )

    def solve_pose(
        self,
        position: Sequence[float] | torch.Tensor,
        quaternion: Sequence[float] | torch.Tensor | None = None,
        *,
        seed: Sequence[float] | torch.Tensor | None = None,
        tool_frame: str | None = None,
    ) -> IkSolution:
        """Solves inverse kinematics for one tool-frame pose.

        Args:
            position: ``(3,)`` target xyz [m] in the robot base frame.
            quaternion: ``(4,)`` target orientation **wxyz**. ``None`` means "position only is specified", which is
                *not* supported and raises — cuRobo's goal pose carries a rotation, and silently substituting identity
                would aim the wrist at a pose the caller never asked for. Pass the current orientation to hold it.
            seed: ``(dof,)`` configuration to seed from. When given, the solver runs velocity-aware local IK around
                it; when ``None`` it runs a global search over the whole joint range. The distinction matters: a
                local solve can fail on a pose that is reachable, and a global solve can return a configuration on the
                far side of a joint limit. Use a seed to continue a motion, and no seed to ask "is this reachable?".
            tool_frame: Frame to solve for. Defaults to :attr:`tool_frame`.

        Returns:
            An :class:`IkSolution`. Failure is reported, never raised.
        """
        from sensetwin.sim.backends import GoalToolPose, JointState, Pose

        if quaternion is None:
            raise ValueError(
                "solve_pose needs an orientation: cuRobo solves full poses, and defaulting to identity would aim "
                "the wrist somewhere the caller did not ask for. Pass the current orientation to hold it."
            )

        device = self._device
        goal = Pose(
            position=torch.as_tensor(position, dtype=torch.float32, device=device).reshape(1, 3),
            quaternion=torch.as_tensor(quaternion, dtype=torch.float32, device=device).reshape(1, 4),
            name=tool_frame or self._tool_frame,
        )
        # ``GoalToolPose`` is 5D — [batch, horizon, links, goalset, dim] — so a static single goal is built via the
        # factory rather than by hand.
        goal_tool_poses = GoalToolPose.from_poses({goal.name: goal})

        current_state = None
        if seed is not None:
            current_state = JointState.from_position(
                self._as_joint_tensor(seed), joint_names=list(self.joint_names)
            )

        result = self._solver.solve_pose(goal_tool_poses=goal_tool_poses, current_state=current_state)

        # ``return_seeds`` stays at its default of 1, so the batch is (1, 1) and index 0 is the solver's chosen
        # solution. Anything else would require ranking seeds here.
        success = bool(result.success.reshape(-1)[0].item())
        q = None
        if success:
            # The raw solution spans *all* joints including the locked fingers; narrowing to the active joints is
            # what keeps it the same length as the action space's arm channel.
            active = self._solver.get_active_js(result.js_solution)
            q = active.position.detach().reshape(-1).clone()

        return IkSolution(
            success=success,
            q=q,
            position_error=float(result.position_error.reshape(-1)[0].item()),
            rotation_error=float(result.rotation_error.reshape(-1)[0].item()),
            solve_time=float(result.solve_time),
        )

    def is_reachable(
        self,
        position: Sequence[float] | torch.Tensor,
        quaternion: Sequence[float] | torch.Tensor,
        *,
        seed: Sequence[float] | torch.Tensor | None = None,
    ) -> bool:
        """Whether an IK solution exists for a tool-frame pose.

        A thin, named wrapper over :meth:`solve_pose` for the question the servoed layer cannot answer. Note that a
        ``False`` here is only as strong as the seed count: the search is stochastic, so "unreachable" means "no
        solution found among :attr:`num_seeds` starts", not a proof of infeasibility.
        """
        return self.solve_pose(position, quaternion, seed=seed).success

    def warm_up(self) -> IkSolution:
        """Pays the one-off kernel-compilation cost so later solve timings are meaningful.

        Solves the forward-kinematics pose of :attr:`default_joint_position` — a pose that is reachable by
        construction, so a failure here means the solver is misconfigured rather than that the goal was hard.

        Returns:
            The warm-up solution, which a caller may assert on.
        """
        pose = self.forward_kinematics(self.default_joint_position)
        return self.solve_pose(pose.position, pose.quaternion, seed=self.default_joint_position)

    # ------------------------------------------------------------------ internals

    def _as_joint_tensor(self, q: Sequence[float] | torch.Tensor) -> torch.Tensor:
        """Coerces a configuration to a ``(1, dof)`` tensor on the solver's device."""
        tensor = torch.as_tensor(q, dtype=torch.float32, device=self._device).reshape(-1)
        if tensor.numel() != self.dof:
            raise ValueError(f"expected {self.dof} joints ({self.joint_names}), got {tensor.numel()}")
        return tensor.reshape(1, -1)
