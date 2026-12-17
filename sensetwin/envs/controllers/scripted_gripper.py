"""Per-step jaw loading and width commands (docs/envs/README.md)."""

from __future__ import annotations
from typing import Any
import torch
from sensetwin.envs.controllers.scripted_grip import (
    GRIPPER_APPROACH_STEP,
    GRIPPER_CONTACT_FORCE,
    GRIPPER_CRAWL_MARGIN,
    GRIPPER_GRASP_FORCE,
    GRIPPER_GRASP_STEPS,
    GRIPPER_PRESS_STEP,
    PAD_GRASP_PRESS,
    contact_hysteresis_step,
    grip_safety_trip,
)
from sensetwin.envs.controllers.scripted_phases import _Gripper, _Phase


class _GripperMixin:
    def _jaw_load_of(self, env: Any) -> torch.Tensor:
        """Returns the force each jaw is holding out, measured from the finger's own spring [N].

        The grip criterion cannot be read off the scene's contact sensor, because that sensor is a single-substep
        sample of a chattering manifold — the same close reads 0.0 N and 72.4 N on consecutive steps — so a threshold
        on it measures the sampling rather than the grip. What is *not* a sample is where the finger ended up: a finger
        is a spring of stiffness ``k`` driving a position command, so the force it is holding out is
        ``k x (realised - commanded)``, exactly, from two position buffers, with no contact model in between.

        The sign is the whole instrument. A jaw the object has **stopped** is held *behind* its command, so the
        difference is positive and the force is the load on the object. A jaw still travelling towards a command it has
        not reached — every jaw in free space — is *ahead* of its command, so the difference is negative. There is no
        third case, which is why a threshold on this quantity is a statement about the object's resistance and nothing
        else.

        Falls back to the contact sensor when the environment does not publish its finger joints. That is not a
        degradation of the real path: it is what a unit test's fake environment is, and the alternative — requiring
        every fake to model a servo — would move the tests away from what they are testing.

        Args:
            env: The environment.

        Returns:
            ``(num_envs, num_jaws)`` signed per-jaw load [N].
        """
        if self._finger_joint_ids is None or self._finger_stiffness is None:
            return env.jaw_forces()
        assert self._gripper_width is not None, (
            "_jaw_load_of runs inside the gripper update, which owns the command"
        )
        realised = env.scene["robot"].data.joint_pos.torch[
            :, list(self._finger_joint_ids)
        ]
        profile = getattr(env, "robot_profile", None)
        if profile is not None and profile.gripper_kind == "robotiq":
            from sensetwin.robots.robotiq import angle_for_width, width_derivative

            command = angle_for_width(self._gripper_width.unsqueeze(-1))
            return (
                self._finger_stiffness
                * (command - realised)
                / width_derivative(realised).abs()
            )

        return self._finger_stiffness * (realised - self._gripper_width.unsqueeze(-1))

    def _pad_press_of(self, env: Any) -> torch.Tensor | None:
        """Returns the deepest press each jaw's pad is carrying [m], ``(num_envs, num_pads)``, or ``None``.

        The second instrument the close can be decided on, and the one a run with pads has to use — see
        :data:`PAD_GRASP_PRESS` for why the finger's spring cannot answer with a pad in between, and
        :meth:`tasks.env.ManipulationTaskEnv.pad_presses` for the read itself. ``None`` is a supported answer rather
        than an error: it is what every run whose sheet declares no pad looks like, and the criterion then reads the
        finger's spring exactly as it always did.

        Args:
            env: The environment.

        Returns:
            ``(num_envs, num_pads)`` press [m], or ``None`` when the run carries no pad.
        """
        read = getattr(env, "pad_presses", None)
        return None if read is None else read()

    def _finger_effort_of(self, env: Any, load: torch.Tensor) -> torch.Tensor:
        """Returns computed finger effort, with legacy spring-load fallback."""
        computed = getattr(env.scene["robot"].data, "computed_torque", None)
        if computed is None or self._finger_joint_ids is None:
            return load
        return computed.torch.reshape(env.num_envs, -1)[
            :, list(self._finger_joint_ids)
        ]

    def _gripper_channel(self, phase: _Phase, env: Any) -> torch.Tensor:
        """Advances the gripper by one step and returns the channel value to emit.

        The width trajectory is the controller's, not the action term's: its
        rate is chosen against measured contact and the grip criterion. Hold
        and open keep their existing width semantics; close delegates to the
        bare-finger or pad criterion before advancing the two-rate ramp.
        """
        assert self._gripper_width is not None
        assert self._grasped is not None
        assert self._grip_failed is not None
        assert self._grip_reason is not None
        assert self._close_complete is not None
        assert self.gripper_action is not None
        closed = float(self.gripper_action.closed_width)
        opened = float(self.gripper_action.open_width)
        if phase.gripper is _Gripper.HOLD:
            width = self._hold_gripper(env)
        elif phase.gripper is _Gripper.OPEN:
            width = self._open_gripper(opened)
        else:
            width = self._close_gripper(env, closed, opened)
        return self._emit_gripper_channel(width, opened, closed)

    def _hold_gripper(self, env: Any) -> torch.Tensor:
        """Keeps the reached width while refreshing all force diagnostics.

        Re-deriving the width would drop a gripped cup. A proportional force
        regulator was rejected on measurement because one gain helps at one
        grasp geometry and destabilises at another.
        """
        self._jaw_forces = env.jaw_forces()
        self._jaw_load = self._jaw_load_of(env)
        self._hand_forces = env.hand_forces()
        return self._gripper_width

    def _open_gripper(self, opened: float) -> torch.Tensor:
        return torch.full_like(self._gripper_width, opened)

    def _close_gripper(
        self, env: Any, closed: float, opened: float
    ) -> torch.Tensor:
        """Samples both instruments, updates the criterion, and ramps width."""
        forces = env.jaw_forces()
        self._jaw_forces = forces
        load = self._jaw_load_of(env)
        self._jaw_load = load
        press = self._pad_press_of(env)
        self._pad_press = press
        # The palm distinguishes rocking (alternating jaw forces) from a
        # hand push (jaws at zero while the palm is loaded).
        self._hand_forces = env.hand_forces()
        touching = (forces > GRIPPER_CONTACT_FORCE).any(dim=-1)
        at_closed = self._gripper_width <= closed + 1e-6
        if press is None:
            contact_ready, load_ready = self._update_bare_grip(
                env, forces, load
            )
        else:
            contact_ready = torch.ones_like(self._grasped)
            load_ready = self._update_pad_grip(press)
        self._record_grip_progress(
            touching, load_ready, contact_ready, press, at_closed
        )
        return self._close_ramp(env, closed, opened)

    def _update_bare_grip(
        self, env: Any, forces: torch.Tensor, load: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Latches safety failures before contact and load verification."""
        effort = self._finger_effort_of(env, load)
        assert self._contact_over_steps is not None
        trip, reason, self._contact_over_steps = grip_safety_trip(
            forces, effort, self._finger_effort_limits,
            self.grasp_contact_force_max, self._contact_over_steps,
            load=load, driven=self._driven_fingers,
            contact_effort_fallback=self.effort_contact_fallback_for(env),
        )
        newly_failed = trip & ~self._grip_failed
        self._grip_reason = torch.where(
            newly_failed, reason, self._grip_reason
        )
        self._grip_failed = self._grip_failed | trip
        if bool(self._grip_failed.all()):
            self._close_finished = True
        assert self._contact_entered is not None
        assert self._contact_steps is not None
        self._contact_entered, self._contact_steps = contact_hysteresis_step(
            forces, self._contact_entered, self._contact_steps
        )
        self._contact_seen |= self._contact_entered
        self._update_centering(self._contact_entered, self._grip_failed)
        contact_ready = self._contact_seen.all(dim=-1)
        if self._grasp_force_by_jaw is None:
            load_ready = (load >= self.grasp_force).all(dim=-1)
        else:
            load_ready = (
                (load >= self._grasp_force_by_jaw) | ~self._driven_fingers
            ).all(dim=-1)
        return contact_ready, load_ready

    def _update_centering(
        self, entered: torch.Tensor, failed: torch.Tensor
    ) -> None:
        """Latches first contact and accumulates only on that safe side."""
        single = entered.sum(dim=-1) == 1
        candidate = torch.where(entered[:, 0], -1, 1).to(
            self._centering_direction.dtype
        )
        unlatched = single & (self._centering_direction == 0)
        self._centering_direction = torch.where(
            unlatched, candidate, self._centering_direction
        )
        latched_side = torch.where(
            self._centering_direction < 0, entered[:, 0], entered[:, 1]
        )
        active = single & latched_side & ~failed
        step = torch.where(active, self._centering_direction * 0.00005, 0.0)
        self._centering_bias = (
            self._centering_bias + step
        ).clamp(-0.002, 0.002)

    def _update_pad_grip(self, press: torch.Tensor) -> torch.Tensor:
        """Reads pad depth and rejects a one-pad, two-sided grip.

        The contact sensor cannot see a pad: it measured 0.00 N while pads
        pressed a cube to 1.2 mm. Every jaw therefore needs its own pad depth.
        """
        jaws = len(self._finger_joint_ids) if self._finger_joint_ids else 1
        loaded = (press >= PAD_GRASP_PRESS).all(dim=-1)
        if press.shape[-1] < jaws:
            loaded = torch.zeros_like(loaded)
        return loaded

    def _record_grip_progress(
        self,
        touching: torch.Tensor,
        load_ready: torch.Tensor,
        contact_ready: torch.Tensor,
        press: torch.Tensor | None,
        at_closed: torch.Tensor,
    ) -> None:
        """Latches contact and counts consecutive loaded criterion steps."""
        # Contact force drops to zero while pads remain on the object, so the
        # crawl gate latches. Pad press must not latch it: gel deformation
        # during free travel would otherwise spend the whole ramp slowly.
        self._touched = self._touched | touching
        loaded = load_ready & (at_closed | (press is not None))
        self._grasp_steps = torch.where(
            loaded,
            self._grasp_steps + 1,
            torch.zeros_like(self._grasp_steps),
        )
        self._grasped = (
            ~self._grip_failed
            & contact_ready
            & loaded
            & (self._grasp_steps >= GRIPPER_GRASP_STEPS)
        )
        self._close_complete = (
            self._grasped | self._grip_failed
            if press is None
            else self._grasped
        )

    def _close_ramp(
        self, env: Any, closed: float, opened: float
    ) -> torch.Tensor:
        """Advances the two-rate ramp to the interference-bounded endpoint.

        The threshold decides whether a grip exists, not its force: stopping
        at the first verified step measured only 2.0 N where the endpoint's
        own press gives 4.6-8.2 N. The ramp therefore continues to ``closed``.
        """
        crawl = (
            float(getattr(env.cfg, "grasp_press", 0.0))
            + GRIPPER_CRAWL_MARGIN
        )
        near = (self._gripper_width - closed) <= crawl
        slow = self._touched | near
        step = torch.where(
            slow,
            torch.full_like(self._gripper_width, GRIPPER_PRESS_STEP),
            torch.full_like(self._gripper_width, GRIPPER_APPROACH_STEP),
        )
        return torch.clamp(self._gripper_width - step, min=closed, max=opened)

    def _emit_gripper_channel(
        self, width: torch.Tensor, opened: float, closed: float
    ) -> torch.Tensor:
        """Opens failed environments and emits a bounded width channel."""
        if self._grip_failed.any():
            width = torch.where(
                self._grip_failed, torch.full_like(width, opened), width
            )
        self._gripper_width = width
        # Vectorised: a per-environment Python loop would synchronise the GPU
        # once per environment on every control step.
        span = opened - closed
        channel = (
            2.0 * (width - closed) / span - 1.0
            if span != 0.0
            else torch.zeros_like(width)
        )
        return torch.clamp(channel, -1.0, 1.0)
