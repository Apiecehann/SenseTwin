"""Construction and per-environment resolution for the scripted controller.

``_SetupMixin`` holds ``__init__`` and everything resolved once against an environment: the close's
budget and the grip criterion, the gravity compensation and the fingers' own stiffness, and the
per-task carry and lift profiles. It is the first base of the assembled controller, because it is
the mixin that defines ``__init__``.
"""

from __future__ import annotations

from typing import Any
import math

import torch

from sensetwin.envs.controllers.scripted_geometry import APPROACH_FROZEN_AXES, CLOSING_AXIS_FREE, CLOSING_AXIS_OBJECT, CLOSING_AXIS_SOURCES, GRASP_APPROACHES, SIDE_APPROACH_AXIS, SIDE_CLOSING_AXIS, TOP_DOWN_APPROACH_AXIS
from sensetwin.envs.controllers.scripted_grip import GRIPPER_GRASP_FORCE, GRIPPER_GRASP_FRACTION, grasp_force_for, resolve_close_budget
from sensetwin.envs.controllers.scripted_motion import MIN_TRAVEL_STEPS, REFERENCE_ACCEL, REFERENCE_STEP, control_dt
from sensetwin.envs.controllers.scripted_phases import LIFT_ACCEL, LIFT_SETTLE_STEPS, LIFT_SPEED, LiftProfile, _Phase, phases_for
from sensetwin.robots.kinematics import ToolPoint, finger_tool_point, servo_lead_factor
from sensetwin.robots.franka import FRANKA_EE_BODY
from sensetwin.robots.gravity import carries_its_own_weight


class _SetupMixin:
    def __init__(
        self,
        arm_action_scale: float | None = None,
        close_budget: int | None = None,
        carry: LiftProfile | None = None,
        gravity_compensation: bool | None = None,
    ) -> None:
        """Initialises the controller.

        Args:
            arm_action_scale: Override for the arm action term's scale; ``None`` reads it from the environment.
            close_budget: Steps the close phase may take [-]; see :data:`CLOSE_BUDGET`. ``None`` (the default) derives
                it from the object — ``resolve_close_budget`` over the gripper's own endpoints and the task's published
                press — so the ramp is long enough by construction rather than by a constant happening to fit every
                object. An explicit value is used *exactly*, with no floor: a diagnostic that asks for a 60-step close
                has to get a 60-step close, or the control arm of a sweep is silently a different experiment.
            carry: How the carry phases move; see :data:`CARRY_PROFILE`. ``None`` (the default) takes whatever the
                environment declares through :meth:`carry_profile_for`, which is ``None`` unless the config asks for a
                pacing. Given explicitly it wins, which is what lets one process run two pacings against one scene.
            gravity_compensation: Whether to model the arm's weight, adding the gravity load's own command offset to
                every joint target (:mod:`hardware.robots.gravity`). ``None`` (the default) **asks the plant**: the
                pose the arm rested at when it was commanded the default pose is the sag the compensation cancels, so
                it decides the question itself — 0.000 rad on a compensated arm, 0.220 rad on the physical one. A
                plant that publishes no hold pose is treated as carrying no weight, which is what a unit test's fake
                environment is.
        """
        self._arm_scale_override = arm_action_scale
        self._close_budget = None if close_budget is None else int(close_budget)
        self._carry = carry
        self._gravity_compensation = gravity_compensation
        self.compensating: bool = False
        """Whether this controller models the arm's weight; resolved against the plant on first use.

        Public because the *action it emits* depends on it and a run's recorded commands are then a record of a
        different controller: one that commands the pose it means, or one that commands a pose the plant will sag
        away from.
        """
        self._gravity: float = 0.0
        self._body_mass: torch.Tensor | None = None
        self._body_offset: int = 1
        self._joint_stiffness: torch.Tensor | None = None
        self.tool: ToolPoint | None = None
        self.joint_ids: tuple[int, ...] = ()
        self.last_phase: str = "unstarted"
        self.last_lead: float = 1.0
        """Lead actually applied on the last setup, for diagnostics."""
        self._phase_index = 0
        self._phase_steps = 0
        self._phase_seen = -1
        self._phase_start: torch.Tensor | None = None
        self._phase_goal: torch.Tensor | None = None
        self._phase_frozen: torch.Tensor | None = None
        """``(num_envs,)`` value of the frozen component at phase entry, for a live phase.

        Named for what it is rather than for ``z``: which component is frozen depends on the approach, and calling it
        ``_phase_goal_z`` is how a side grasp would end up freezing the wrong one without anything noticing.
        """
        """``(num_envs,)`` height frozen at phase entry, so a live phase re-aims in the plane only. See `PHASES`."""
        self._travel_steps = MIN_TRAVEL_STEPS
        self._phase_budget = 0
        """Steps the active phase may take, grown at entry from the length of the profile it is running.

        Kept per phase rather than read from ``_Phase.max_steps`` because the declared value is a *floor*: a phase whose
        profile is longer than its budget needs the longer budget, and the length is only known once the distance is
        measured. See :meth:`_enter_phase` and :data:`LIFT_BUDGET_MARGIN`.
        """
        self._phase_distance = 0.0
        """Distance the phase's reference has to cover [m], which is what sizes its speed profile."""
        self._phase_cruise = REFERENCE_STEP
        self._phase_accel = REFERENCE_ACCEL
        """The active phase's own profile, resolved at phase entry from :attr:`_Phase.speed` and ``accel``.

        Kept per phase rather than read from the constants every step because a phase may override them, and re-deciding
        the profile mid-phase would change the arm's speed the moment a caller touched the config.
        """
        self._joint_target: torch.Tensor | None = None
        self._hold_target: torch.Tensor | None = None
        self.lead: torch.Tensor | None = None
        """Per-joint lead that compensates the joint servo's lag, resolved from the gains the simulation holds."""
        self._gripper_width: torch.Tensor | None = None
        """``(num_envs,)`` width the gripper is currently commanded to [m, per jaw]."""
        self._grasped: torch.Tensor | None = None
        """``(num_envs,)`` bool: both jaws are holding at least :attr:`grasp_force`, i.e. the grip is **verified**."""
        self._touched: torch.Tensor | None = None
        """``(num_envs,)`` bool: this close has contacted the object at least once.

        Latched for the length of the close and cleared when the next one starts, because the reported force returns to
        zero while the pads are demonstrably on the object — see :meth:`_gripper_channel`.
        """
        self._jaw_forces: torch.Tensor | None = None
        """``(num_envs, num_jaws)`` most recent jaw contact-force magnitudes [N], for diagnostics.

        This is the *contact sensor's* channel — the scene's own ``net_forces_w`` reduced to a magnitude. It is what the
        crawl gate latches on ("has a pad met the object at all"), and it is not what the grip criterion reads: see
        :attr:`_jaw_load`, and :meth:`_jaw_load_of` for why the two cannot be the same channel.
        """
        self._jaw_load: torch.Tensor | None = None
        """``(num_envs, num_jaws)`` force each jaw is holding out, from the finger's own spring [N].

        Signed, and that is the point: a jaw the object has stopped reads positive, and a jaw still on its way to its
        commanded position reads *negative*. See :meth:`_jaw_load_of`.
        """
        self._pad_press: torch.Tensor | None = None
        """``(num_envs, num_pads)`` deepest press each jaw's pad is carrying [m], for diagnostics.

        The channel the criterion actually reads when the jaws carry pads — see :data:`PAD_GRASP_PRESS` — and ``None``
        for a run whose sheet declares no pad. Kept beside :attr:`_jaw_load` because the two are the same question asked
        of the two things a jaw can be: what the object stopped, and what the elastomer in front of it took instead.
        """
        self.grasp_force: float = GRIPPER_GRASP_FORCE
        """Per-jaw force the close must establish before it calls the grip verified [N].

        Resolved from the object's own press and the finger's own stiffness by :meth:`_ensure_ready`; this default is
        what a controller that has not seen an environment yet answers with, and what a test with a fingerless fake
        environment keeps answering with.
        """
        self._finger_joint_ids: tuple[int, ...] | None = None
        """Joint indices of the two fingers, or ``None`` if the environment does not publish them.

        ``None`` is a supported state rather than an error: it is what a unit test's fake environment looks like, and
        the criterion then falls back to the contact sensor.
        """
        self._finger_stiffness: torch.Tensor | None = None
        """``(num_envs, num_fingers)`` the fingers' own position gains [N/m], which turn a deflection into a force."""
        self._hand_forces: torch.Tensor | None = None
        """``(num_envs, 1)`` most recent palm force magnitude [N], for diagnostics.

        Read on the same steps as :attr:`_jaw_forces` so the two can be compared: a palm collision with both jaws at
        zero is the failure the jaw channels cannot report.
        """
        self.gripper_action: Any = None
        """The gripper action term, resolved on first use so a width can be converted into a channel value."""
        self.hand_body_id: int = -1
        """Body index of the hand, whose frame the orientation task holds."""
        self._approach_axis: torch.Tensor | None = None
        """``(3,)`` world direction the hand's approach axis is driven to."""
        self._approach: str = "top"
        """Which approach the targets are built for, from the task config; see :data:`GRASP_APPROACHES`.

        Defaulted rather than left unset so that :meth:`_target_for` is answerable on a bare instance: it is a pure
        function of the mode plus the object's pose, and the tests that check its arithmetic should not have to stand up
        a simulator to ask. :meth:`_ensure_ready` overwrites it from ``env.cfg.grasp_approach``.
        """
        self._frozen_axes: tuple[int, ...] = APPROACH_FROZEN_AXES["top"]
        """World components a live phase freezes; see :data:`APPROACH_FROZEN_AXES`."""
        self.phases: tuple[_Phase, ...] = phases_for("top", self._close_budget)
        """The phase sequence for this approach; see :data:`APPROACH_PHASES`. Re-resolved against the environment's own
        approach by :meth:`_ensure_ready`, so the constructor's default is only what a bare instance answers with."""
        self._closing_axis: torch.Tensor | None = None
        """``(3,)`` world direction the jaws' closing axis is driven to, or ``None`` to leave the spin free.

        ``None`` for a top-down grasp, where every roll keeps the jaws horizontal and pinning it would only remove
        freedom the arm can use — unless the task asks for :data:`CLOSING_AXIS_OBJECT`, which fills it in from the
        object's own face on the cycle's first step. Set for a side grasp — see :data:`SIDE_CLOSING_AXIS`.
        """
        self._closing_axis_source: str = CLOSING_AXIS_FREE
        """Which of :data:`CLOSING_AXIS_SOURCES` the task asked for; see
        :attr:`~tasks.cfg.ManipulationTaskCfg.grasp_closing_axis`."""
        self.last_closing_error: float = 0.0
        """Angle between the jaws' closing axis and the direction it is driven to on the most recent step [rad]."""
        self.last_approach_error: float = 0.0
        """Angle between the hand's approach axis and the axis it is being driven to on the most recent step [rad].

        This is the orientation half of the pose task, and it is the number that says whether the hand is actually
        pointing the way the approach needs. A large value here with a small *position* error means the two halves of
        the task are fighting and position is winning — which for a side grasp is exactly the difference between
        approaching the cup horizontally and approaching it from above while sliding sideways.
        """

    # ------------------------------------------------------------------ setup

    def close_budget_for(self, *, open_width: float, closed_width: float, press: float) -> int:
        """Returns the close's step budget this controller will use for one gripper and one object [-].

        Split out of :meth:`_ensure_ready` so the *decision* is testable without standing up a simulator, and so the
        controller has exactly one answer to "how long is the close": an explicit ``close_budget`` from the constructor wins
        outright, and otherwise the budget is derived from the object — see :func:`resolve_close_budget`.

        Args:
            open_width: The gripper's open endpoint [m, per jaw].
            closed_width: The gripper's closed endpoint [m, per jaw].
            press: Interference past the object's surface the endpoint commands [m].

        Returns:
            The budget in control steps.
        """
        if self._close_budget is not None:
            return self._close_budget
        return resolve_close_budget(open_width, closed_width, press)

    def _ensure_ready(self, env: Any) -> None:
        """Resolves the robot, tool point and joint order on first use.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Raises:
            RuntimeError: If the robot exposes no arm joints.
        """
        if self.tool is not None:
            return
        robot = env.scene["robot"]
        from sensetwin.robots.profiles import robot_profile
        profile = robot_profile(getattr(env.cfg, "robot", "franka_panda"))
        joint_ids, joint_names = robot.find_joints([profile.arm_joints], preserve_order=True)
        if len(joint_names) != 7:
            raise RuntimeError(f"expected 7 arm joints, found {joint_names}")
        self.joint_ids = tuple(int(i) for i in joint_ids)
        self.tool = finger_tool_point(robot, profile.finger_bodies)
        if profile.gripper_kind == "robotiq":
            from dataclasses import replace
            self.tool=replace(self.tool,local_offset=profile.tool_local_offset)
        num_jacobian_bodies = int(robot.data.body_link_jacobian_w.torch.shape[1])
        if max(self.tool.jacobian_rows) >= num_jacobian_bodies:
            raise RuntimeError(
                f"tool point {self.tool.name} maps to Jacobian rows {self.tool.jacobian_rows} but the Jacobian has "
                f"only {num_jacobian_bodies} body rows; the fixed/floating-base row offset is wrong"
            )
        self._joint_target = robot.data.joint_pos.torch[:, list(self.joint_ids)].clone()
        self.lead = servo_lead_factor(
            robot.data.joint_stiffness.torch[:, list(self.joint_ids)],
            robot.data.joint_damping.torch[:, list(self.joint_ids)],
            control_dt(env),
        )
        self.last_lead = float(self.lead.max())
        self._resolve_gravity_compensation(env, robot)

        # The orientation task needs the *hand's* own frame, not a finger's: a finger is a prismatic child, so its
        # orientation equals the hand's up to a constant offset that this module has no way to know.
        hand_ids, hand_names = robot.find_bodies([profile.hand_body], preserve_order=True)
        if len(hand_names) != 1:
            raise RuntimeError(f"expected one end-effector body {FRANKA_EE_BODY!r}, found {hand_names}")
        self.hand_body_id = int(hand_ids[0])
        self._approach = str(getattr(env.cfg, "grasp_approach", "top"))
        if self._approach not in GRASP_APPROACHES:
            raise ValueError(f"unknown grasp_approach {self._approach!r}; expected one of {GRASP_APPROACHES}")
        self._frozen_axes = APPROACH_FROZEN_AXES[self._approach]
        self._closing_axis_source = str(getattr(env.cfg, "grasp_closing_axis", CLOSING_AXIS_FREE))
        if self._closing_axis_source not in CLOSING_AXIS_SOURCES:
            raise ValueError(
                f"unknown grasp_closing_axis {self._closing_axis_source!r}; expected one of {CLOSING_AXIS_SOURCES} "
                f"(`auto` is resolved by the task, where the pads are known)"
            )
        self._closing_axis = (
            None
            if self._approach == "top" or self._closing_axis_source == CLOSING_AXIS_OBJECT
            else torch.tensor(SIDE_CLOSING_AXIS, dtype=torch.float32, device=env.device)
        )
        self._approach_axis = torch.tensor(
            TOP_DOWN_APPROACH_AXIS if self._approach == "top" else SIDE_APPROACH_AXIS,
            dtype=torch.float32,
            device=env.device,
        )
        if self._approach == "side":
            pitch = math.radians(float(getattr(env.cfg, "side_grasp_pitch_deg", 0.0)))
            if not 0.0 <= pitch < math.pi / 2:
                raise ValueError("side_grasp_pitch_deg must be in [0, 90)")
            self._approach_axis *= math.cos(pitch)
            self._approach_axis[2] = -math.sin(pitch)

        # The gripper is commanded by *width*, so the controller needs the term to translate a width into a channel value
        # and to know the two endpoints.
        self.gripper_action = env.action_manager.get_term("gripper_action")
        self._gripper_width = torch.full(
            (env.num_envs,), float(self.gripper_action.open_width), dtype=torch.float32, device=env.device
        )
        self._grasped = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        self._grasp_steps = torch.zeros((env.num_envs,), dtype=torch.int32, device=env.device)
        """``(num_envs,)`` consecutive steps both jaws have been loaded, which is what confirms a grip."""
        self._touched = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        """``(num_envs,)`` whether the current close has touched the object; see :attr:`_touched` in ``__init__``."""

        # The close's *pacing* is resolved last, because it is derived from the two endpoints above and from the press
        # the task publishes — both of which are only available here. See `close_steps_needed`: a budget below the
        # ramp's own length does not shorten the ramp, it truncates it, and the object is then held by the force a
        # truncated press happens to produce rather than by the criterion.
        budget = self.close_budget_for(
            open_width=float(self.gripper_action.open_width),
            closed_width=float(self.gripper_action.closed_width),
            press=float(getattr(env.cfg, "grasp_press", 0.0)),
        )
        self.phases = phases_for(
            self._approach,
            budget,
            self.lift_profile_for(env),
            self._carry if self._carry is not None else self.carry_profile_for(env),
        )
        self._resolve_grip_criterion(env, robot)

    def _resolve_grip_criterion(self, env: Any, robot: Any) -> None:
        """Resolves the grip criterion's own instrument and threshold from the environment [N].

        The criterion needs a force the close can actually *reach*, and the two numbers that say what that is are the
        finger's own spring and the press the task commands — neither of which exists until an environment stands in
        front of it. See :data:`GRIPPER_GRASP_FRACTION` for why the criterion is a fraction of the press rather than a
        number of newtons, and :data:`PAD_GRASP_PRESS` for what the criterion reads when the jaws carry pads instead.

        **A method rather than four lines inlined, and that is a fix rather than a tidy-up.** These lines used to sit at
        the end of :meth:`_ensure_ready` and, after a later insertion, *below two returns inside*
        :meth:`carry_profile_for` — unreachable, so ``_finger_joint_ids`` was never populated with anything but ``None``
        on a real scene and the criterion silently fell back to the contact sensor on every run that ever shipped. It
        read as a coded path because the unit tests arm the fields by hand
        (``tests/control/test_scripted_grip.py``); what was missing was a test that reaches it through its call site, and
        ``tests/integration/test_tactile_pad.py`` now asserts the resolved state after a real ``act``.

        Args:
            env: The environment, for the press it commands and the fingers it publishes.
            robot: The articulation, for the fingers' own stiffness [N/m].
        """
        fingers = getattr(env, "finger_joint_ids", None)
        if fingers is None or len(fingers) == 0:
            # No servo to read: the criterion keeps the module's own fallback value and reads the contact sensor, which
            # is what a unit test's fake environment is. See `_jaw_load_of`.
            return
        self._finger_joint_ids = tuple(int(i) for i in fingers)
        self._finger_stiffness = robot.data.joint_stiffness.torch.reshape(env.num_envs, -1)[
            :, list(self._finger_joint_ids)
        ]
        stiffness_for_width=float(self._finger_stiffness.mean().item())
        profile=getattr(env,"robot_profile",None)
        if profile is not None and profile.gripper_kind == "robotiq":
            from sensetwin.robots.robotiq import angle_for_width, width_derivative
            angle=torch.tensor(angle_for_width(env.cfg.gripper_closed_q),device=env.device)
            stiffness_for_width/=float(width_derivative(angle).square())
        self.grasp_force = grasp_force_for(
            float(getattr(env.cfg, "grasp_press", 0.0)),
            stiffness_for_width,
            fraction=self.grasp_fraction_for(env),
        )

    def _resolve_gravity_compensation(self, env: Any, robot: Any) -> None:
        """Decides whether this controller models the arm's weight, and caches the model's own inputs.

        The decision is made from the **plant**, not from a flag. The environment has already held the arm at its
        default pose and recorded where the servo came to rest, and that offset *is* the sag this compensation cancels
        (:mod:`hardware.robots.gravity`): an arm whose weight is compensated answers 0.000 rad and is left alone, the
        physical robot answers 0.220 rad and gets its own load added back into its commands, and a plant that publishes
        no hold pose at all gets nothing — a controller cannot model what it has not seen, which is also what a unit
        test's fake environment is.

        Args:
            env: The environment, for the hold pose it measured and for the gravity it runs under.
            robot: The articulation, for the body masses, the Jacobians' body order and the joint gains.
        """
        requested = self._gravity_compensation
        if requested is None:
            held = getattr(env, "arm_hold_joint_pos", None)
            # Same `find_joints(["panda_joint.*"], preserve_order=True)` call as this controller's own, so the two are
            # in one order; see `tasks.env.MoveCupEnv.arm_joint_ids`, which is what the env measured it in.
            columns = list(self.joint_ids)
            requested = held is not None and carries_its_own_weight(
                robot.data.default_joint_pos.torch[:, columns], held[:, columns]
            )
        self.compensating = bool(requested)
        if not self.compensating:
            return
        gravity = getattr(getattr(env.cfg, "sim", None), "gravity", (0.0, 0.0, -9.81))
        self._gravity = abs(float(gravity[2]))
        self._body_mass = robot.data.body_mass.torch.reshape(env.num_envs, -1)
        self._body_offset = 0 if int(getattr(robot, "num_base_dofs", 0) or 0) else 1
        # The **full** joint stiffness rather than the arm's seven columns, because the compensator selects its own
        # columns by joint id the way every other read of this asset does — two selections made in two places is how a
        # compensator ends up dividing one joint's load by another joint's gain.
        self._joint_stiffness = robot.data.joint_stiffness.torch

    @staticmethod
    def carry_profile_for(env: Any) -> LiftProfile | None:
        """Returns the pacing this environment gives the carry phases, or ``None`` for the cycle's own reference.

        Read from the config for the same reason the lift's profile is: the solver is not reproducible run to run, so
        an arm of a sweep has to be run as several arms inside one physics scene. A config that declares neither
        ``carry_speed`` nor ``carry_accel`` asks for no pacing at all, which is what the task ships — see
        :data:`CARRY_PROFILE` for the measurement that leaves it open.

        Args:
            env: The environment.

        Returns:
            The carry profile, or ``None``.
        """
        speed = getattr(env.cfg, "carry_speed", None)
        accel = getattr(env.cfg, "carry_accel", None)
        if speed is None and accel is None:
            return None
        return LiftProfile(
            settle_steps=int(getattr(env.cfg, "carry_settle_steps", 0)),
            speed=REFERENCE_STEP if speed is None else float(speed),
            accel=REFERENCE_ACCEL if accel is None else float(accel),
        )

    @staticmethod
    def grasp_fraction_for(env: Any) -> float:
        """Returns the grip criterion's fraction for this environment, or :data:`GRIPPER_GRASP_FRACTION` [-].

        Read from the config for the same reason the lift's profile is: the solver is not reproducible run to run, so
        an arm of a sweep has to be run as several arms inside one physics scene, and a value fixed at construction
        could not be swept at all.

        Args:
            env: The environment.

        Returns:
            The fraction of the press's own force a jaw must carry.
        """
        return float(getattr(env.cfg, "grasp_fraction", GRIPPER_GRASP_FRACTION))

    @staticmethod
    def lift_profile_for(env: Any) -> LiftProfile:
        """Returns the lift profile an environment asks for, or :data:`LIFT_PROFILE` if it asks for nothing.

        Read from the environment's config rather than fixed here, because the lift's motion is the one part of the
        cycle whose right answer is a measurement and a measurement needs a sweep to share one physics scene across its
        arms. This is the same seam, for the same reason, as the task's
        :attr:`~tasks.move_cup.cfg.MoveCupCfg.side_grasp_height`, and the module constant is only a fallback for an
        environment that declares nothing.

        Args:
            env: The environment.

        Returns:
            The lift profile to build the cycle's phases with.
        """
        return LiftProfile(
            settle_steps=int(getattr(env.cfg, "lift_settle_steps", LIFT_SETTLE_STEPS)),
            speed=float(getattr(env.cfg, "lift_speed", LIFT_SPEED)),
            accel=float(getattr(env.cfg, "lift_accel", LIFT_ACCEL)),
        )
