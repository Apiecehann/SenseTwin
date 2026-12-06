"""Per-step jaw loading and width commands (docs/06-control §5b)."""

from __future__ import annotations
from typing import Any
import torch
from sensetwin.envs.controllers.scripted_grip import GRIPPER_APPROACH_STEP, GRIPPER_CONTACT_FORCE, GRIPPER_CRAWL_MARGIN, GRIPPER_GRASP_FORCE, GRIPPER_GRASP_STEPS, GRIPPER_PRESS_STEP, PAD_GRASP_PRESS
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

    def _gripper_channel(self, phase: _Phase, env: Any) -> torch.Tensor:
        """Advances the gripper by one step and returns the channel value to emit.

        The width trajectory is the controller's, not the action term's, and that is the whole point of the width channel:
        a *rate* has to be chosen against the measured force, and only here is the force visible.

        The close is a two-rate ramp. It gives up :data:`GRIPPER_APPROACH_STEP` per step while the jaws are clear, drops
        to :data:`GRIPPER_PRESS_STEP` once either jaw touches **or the jaw is within
        :data:`GRIPPER_CRAWL_MARGIN` of the object's surface**, and calls the grip established once *both* jaws carry
        :attr:`grasp_force` — measured from the fingers' own springs, see :meth:`_jaw_load_of`. One rate cannot do this
        job: a rate coarse enough to cross the 10 mm of free travel in reasonable time moves the normal force ~47 N per
        step at this contact stiffness, which cannot resolve the force it is supposed to stop on — and that is the whole
        of :data:`GRIPPER_CRAWL_MARGIN`, which is why the gate is a distance rather than the force it first was.

        The width is held where the criterion is met, and the two channels are read side by side because they answer
        different questions: the contact sensor says *whether a pad has met the object* (the crawl gate latches on it),
        and the deflection says *whether the object is holding the pad back* (the criterion reads it).

        Args:
            phase: The active phase.
            env: The environment.

        Returns:
            ``(num_envs,)`` channel values in ``[-1, 1]``.
        """
        assert (
            self._gripper_width is not None
            and self._grasped is not None
            and self.gripper_action is not None
        )
        closed = float(self.gripper_action.closed_width)
        opened = float(self.gripper_action.open_width)

        if phase.gripper is _Gripper.HOLD:
            # Keep the width the close reached. Re-deriving it would drop a gripped cup, and *regulating* it is not the
            # simple answer it looks like: a proportional force regulator on this contact was rejected on measurement,
            # because one gain helps at one grasp geometry and destabilises at another.
            self._jaw_forces = env.jaw_forces()
            self._jaw_load = self._jaw_load_of(env)
            self._hand_forces = env.hand_forces()
            width = self._gripper_width
        elif phase.gripper is _Gripper.OPEN:
            width = torch.full_like(self._gripper_width, opened)
        else:
            forces = env.jaw_forces()
            self._jaw_forces = forces
            load = self._jaw_load_of(env)
            self._jaw_load = load
            press = self._pad_press_of(env)
            self._pad_press = press
            # The palm has its own sensor, and it is read on the same branch as the jaws because the two failures this
            # close produces are told apart by *which* channel is non-zero: alternating jaw forces mean the pads are
            # rocking the cup, while the jaws at zero with the palm loaded means the hand is pushing it. A jaw-only
            # sensor reports the second as "found nothing".
            self._hand_forces = env.hand_forces()
            touching = (forces > GRIPPER_CONTACT_FORCE).any(dim=-1)
            # Latched, because the reported force drops back to zero *while the pads are on the object*: the trace of
            # the cube close reads (1.89, 5.83), then (0.00, 0.00), then (19.66, 0.81), then (0.00, 0.00) on four
            # consecutive steps. A per-step test therefore hands the close back to the 0.5 mm rate in the middle of the
            # contact, which drives the jaw 10x deeper and is a positive-feedback loop around the very force that is
            # supposed to stop it. This is the same chatter that `GRIPPER_GRASP_STEPS` already debounces one branch
            # down; only that branch was debounced.
            if press is None:
                loaded = (load >= self.grasp_force).all(dim=-1)
            else:
                # **With pads the criterion reads the pads, in the pads' own units.** The contact sensor cannot see a pad
                # at all (measured: 0.00 N while the pads press a cube to 1.2 mm), so "both jaws have met the object"
                # has to come from the pad too. `one_per_jaw` is not a formality: a sheet may declare a pad on one jaw
                # only, and a single pad pressing an object is not a two-sided grip however hard it presses.
                jaws = len(self._finger_joint_ids) if self._finger_joint_ids else 1
                loaded = (press >= PAD_GRASP_PRESS).all(dim=-1)
                if press.shape[-1] < jaws:
                    loaded = torch.zeros_like(loaded)
            # **The crawl gate is the *distance* half and only that half, for a pad run.** `press > PAD_GRASP_PRESS` used
            # to latch `_touched` here, and with pads in the jaws it latches on the first step of every close: the gel is
            # deformed by the *ramp itself* and by the arm's own motion, so the channel reads 0.3-1.3 mm with nothing
            # between the pads while `PAD_GRASP_PRESS` is 0.05 mm. A latched `_touched` replaces the whole close's
            # `GRIPPER_APPROACH_STEP` with `GRIPPER_PRESS_STEP`, so the 9 mm of free travel and the 3 mm of crawl that
            # :func:`close_steps_needed` budgets for all come out of the slow rate: measured on the cube, the close
            # ended **8.1 mm above its endpoint** reading **0.26 mm** of the commanded 2 mm, and the cube slid through
            # the grip at **0.7x** the hand's speed.
            self._touched = self._touched | touching
            # Count consecutive loaded steps rather than latching on one: the reported force spikes, and a spike is
            # not a grip (see GRIPPER_GRASP_STEPS).
            self._grasp_steps = torch.where(
                loaded, self._grasp_steps + 1, torch.zeros_like(self._grasp_steps)
            )
            self._grasped = self._grasp_steps >= GRIPPER_GRASP_STEPS
            # Slow for contact *or* for being close to the endpoint, and the second half is the one that matters: see
            # GRIPPER_CRAWL_MARGIN for why a force gate crosses the criterion in a single step.
            crawl = float(getattr(env.cfg, "grasp_press", 0.0)) + GRIPPER_CRAWL_MARGIN
            near = (self._gripper_width - closed) <= crawl
            slow = self._touched | near
            step = torch.where(
                slow,
                torch.full_like(self._gripper_width, GRIPPER_PRESS_STEP),
                torch.full_like(self._gripper_width, GRIPPER_APPROACH_STEP),
            )
            width = torch.clamp(self._gripper_width - step, min=closed, max=opened)
            # The ramp runs to its endpoint even once the criterion is met, and that is a deliberate half of this
            # change. Holding the width at the first step the criterion passed sound like the safe reading of "the grip
            # is established" — but it makes the *threshold* the grip force, and the measured consequence was a grip of
            # **2.0 N** where the endpoint's own press gives **4.6-8.2 N** (the ramp stops 1 mm short instead of 2.4).
            # The threshold's job is to say whether a grip exists, not to size one: the endpoint is already bounded by
            # the object's own interference (`closed = radius - press`), so pressing to it is bounded by construction,
            # and a criterion that trims the press is a criterion that has become a controller. The precedent is a force
            # *regulator* on this contact that was measured as not safely usable.

        self._gripper_width = width
        # Vectorised rather than per-environment: this runs every control step, and a Python loop over a device tensor
        # would synchronise the GPU once per environment per step.
        span = opened - closed
        channel = (
            2.0 * (width - closed) / span - 1.0
            if span != 0.0
            else torch.zeros_like(width)
        )
        return torch.clamp(channel, -1.0, 1.0)
