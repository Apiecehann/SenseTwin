"""The surfaces a controller, a tool and the MDP read off the environment.

Four groups, and each of them is a *live* read rather than a copy: the arm channel that undoes the action term's affine
coding, the slot indices and the object pose/velocity bindings the MDP's kernels select through, the gripper contact
forces, and the gel pads' own press. They are apart from the scene build and the reset chain because none of them is a
build step: a model, a scripted expert and a diagnostic all call them between steps.
"""

from __future__ import annotations

import torch
import warp as wp

from sensetwin.envs.eef_actions import _EefChannels
from sensetwin.sensors.tactile.tactile import pad_press, tactile_entity_name
from sensetwin.envs.cfg import CONTACT_SENSOR, HAND_CONTACT_SENSOR


class _Channels(_EefChannels):
    # ------------------------------------------------------------------ spec / task

    @property
    def spec(self):  # noqa: D401 - see tasks.interfaces.Task
        """The task spec, derived from the task object."""
        return self.task.spec

    def success_check(self, state):  # noqa: D401 - see tasks.interfaces.Task
        """Delegates to the pure reference predicate."""
        return self.task.success_check(state)

    # ------------------------------------------------------------------ the action channel

    def arm_channel_actions(self, targets: torch.Tensor, *, clip: float | None = None) -> torch.Tensor:
        """Returns the arm channels that command ``targets``: resolved joint targets [rad], as a recording stores them.

        The arm action term reads its channel as an **affine coding of the target** —
        ``target = offset + scale * a``, ``scale`` from ``ActionsCfg.arm_action`` and ``offset`` the pose the
        articulation's own defaults hold (``use_default_offset``) — so a controller whose answer is a *target* has to
        undo that coding before the term sees it. The scripted expert does exactly this inline
        (``control/scripted.py``) and the gripper needs nothing undone, because its recorded value *is* its channel;
        a model trained on a recording answers targets too, which is what ``policy.actions`` calls this for.

        The offset is read from the articulation rather than stated here because it is the asset's: a task that
        changed the robot's default pose would move the map with it, and one that resolved the map by hand would keep
        commanding the old pose. The joint order is :attr:`arm_joint_ids`, which is the order the MDP and the recording
        both use.

        Args:
            targets: ``(..., 7)`` resolved joint targets [rad], in :attr:`arm_joint_ids` order.
            clip: Symmetric clip applied to the channel, or ``None`` for none. The term does not clip, so a caller that
                wants one says so — the expert clips to 4, which is its own safety limit rather than the term's.

        Returns:
            The same shape, in the action vector's units.

        Raises:
            ValueError: If the targets are not one value per arm joint, or the term's scale is not one number for all
                of them. A per-joint scale is expressed as a dict keyed by joint *expression*, and resolving one here
                would be a second implementation of the manager's own name matching.
        """
        arm = len(self.arm_joint_ids)
        _validate_arm_width(targets, arm)
        scale = _arm_scale(self.cfg.actions.arm_action)
        robot = self.scene["robot"]
        offset = robot.data.default_joint_pos.torch[:, list(self.arm_joint_ids)].to(
            device=targets.device, dtype=torch.float32
        )
        action = (targets.to(dtype=torch.float32) - offset) / float(scale)
        if clip is not None:
            action = action.clamp(-float(clip), float(clip))
        return action

    # ------------------------------------------------------------------ object accessors

    @property
    def target_slot(self) -> torch.Tensor:
        """Slot index of the object to move, per environment, as an ``int64`` tensor."""
        return self._target_slot_torch.long()

    @property
    def reference_slot(self) -> torch.Tensor:
        """Slot index of the object it moves relative to, per environment, as an ``int64`` tensor."""
        return self._reference_slot_torch.long()

    @property
    def side_sign(self) -> torch.Tensor:
        """Requested placement side (``+1``/``-1``), per environment, as a ``float32`` tensor."""
        return self._side_sign_torch

    @property
    def reference_reset_pos(self) -> torch.Tensor:
        """The goal captured at reset, per environment, ``(num_envs, 3)`` in the world [m]."""
        return self._reference_pos_torch

    def object_pose_warps(self) -> tuple[wp.array, ...]:
        """Returns the live world-pose binding of each object, in slot order.

        Returns:
            One ``(num_envs, 1)`` ``transformf`` array per slot, read straight from the simulation.
        """
        names = self.object_slots or self.object_names
        return tuple(self.scene[name].data.body_link_pose_w.warp for name in names)

    def object_vel_warps(self) -> tuple[wp.array, ...]:
        """Returns the live world COM-velocity binding of each object, in slot order.

        Returns:
            One ``(num_envs, 1)`` ``spatial_vectorf`` array per slot, read straight from the simulation.
        """
        names = self.object_slots or self.object_names
        return tuple(self.scene[name].data.body_com_vel_w.warp for name in names)

    def contact_force_warps(self) -> wp.array:
        """Returns the live gripper contact-force binding.

        The Newton contact sensor hands back a pinned ``ProxyArray`` for ``net_forces_w``, so this is the simulation's
        own buffer — one ``(num_envs, num_fingers)`` array of ``vec3f`` net contact forces in the world frame, not a
        copy gathered per step. With no filter expression configured, each entry is the net force on that jaw from
        everything it touches, so a non-zero magnitude means contact.

        Returns:
            A ``(num_envs, sensed_bodies)`` ``vec3f`` array in the sensor's body order [N].

        Raises:
            RuntimeError: If the scene has no contact sensor.
        """
        if CONTACT_SENSOR not in self.scene.keys():
            raise RuntimeError(
                "the scene has no contact sensor: the task config's sensor block declares no contact entry, and a "
                "sensor a config does not declare does not exist (`docs/envs/README.md`) — add one "
                "(`{name: contact, kind: contact, bodies: 'panda_.*finger'}`)"
            )
        forces = self.scene[CONTACT_SENSOR].data.net_forces_w
        if forces is None:
            raise RuntimeError("the contact sensor has not produced net_forces_w yet")
        return forces.warp

    def jaw_forces(self) -> torch.Tensor:
        """Returns per-jaw contact-force magnitudes [N] as torch, shape ``(num_envs, num_jaws)``.

        A controller speaks torch and the dependency rules keep ``warp`` inside the MDP and this concrete environment, so
        the magnitude reduction lives here rather than at every call site. The magnitude is what a grasp decision needs:
        the force is a world-frame vector, and a jaw pressing on an object from any direction is in contact.

        Returns:
            A ``(num_envs, 2)`` float tensor on the environment device.
        """
        from sensetwin.envs.mdp.force import jaw_body_indices
        forces = wp.to_torch(self.contact_force_warps())
        return torch.linalg.norm(forces[:, jaw_body_indices(self)], dim=-1)

    def pad_presses(self) -> torch.Tensor | None:
        """Returns the deepest press each declared gel pad is carrying [m], ``(num_envs, num_pads)``, or ``None``.

        The pad's half of the jaw channels above, and it exists for the reason :meth:`jaw_forces` cannot answer it: **a
        pad is what touches the object, and no contact sensor reports a pad** — the contact is a particle interaction and
        the pad's own articulation does not collide with the object at all (§14.5), so a jaw carrying one reads **0.00 N**
        on the object it is pressing. What a pad can report is its own deformation, which is
        :func:`sensetwin.sensors.tactile.pad_press`: the deepest displacement of its coat along the pad's thickness.

        One column per tactile entry, **in the order the config declares them**, and ``None`` for a run whose sensors
        block declares no pad at all — a shape rather than an empty tensor, because a task with no pads has no pad channel
        and a caller deciding on one has to be able to tell the two apart. Which jaw a column belongs to is the entry's
        own ``bind``; a caller that needs one pad per jaw counts the columns, which is what keeps a one-pad sheet from
        reading as a two-sided grip.

        Returns:
            A ``(num_envs, num_pads)`` float tensor on the environment device, or ``None``.
        """
        if not self._pad_specs:
            return None
        presses = [
            pad_press(self.scene[tactile_entity_name(spec.name)]).reshape(self.num_envs, 1)
            for spec in self._pad_specs
        ]
        return torch.cat(presses, dim=1)

    def hand_forces(self) -> torch.Tensor:
        """Returns the palm's contact-force magnitude [N] as torch, shape ``(num_envs, 1)``.

        The palm needs its own sensor because the jaw channels are blind to it: a palm driving an object through the
        table leaves both jaws reading 0.0 N, which is indistinguishable from a close that found nothing. That is a
        second failure mode with no signature in the jaw channels, so this is the signal that separates it from the
        rocking the jaw forces *do* show.

        Returns:
            A ``(num_envs, 1)`` float tensor on the environment device.

        Raises:
            RuntimeError: If the scene has no hand contact sensor.
        """
        if HAND_CONTACT_SENSOR not in self.scene.keys():
            raise RuntimeError(
                "the scene has no hand contact sensor: the task config's sensor block declares no such entry — add "
                "`{name: hand_contact, kind: contact, bodies: panda_hand}` (`docs/envs/README.md`)"
            )
        forces = self.scene[HAND_CONTACT_SENSOR].data.net_forces_w
        if forces is None:
            raise RuntimeError("the hand contact sensor has not produced net_forces_w yet")
        return torch.linalg.norm(wp.to_torch(forces), dim=-1)


def _validate_arm_width(targets: torch.Tensor, arm: int) -> None:
    if int(targets.shape[-1]) != arm:
        raise ValueError(
            f"the arm action term has {arm} channel(s) and this is "
            f"{tuple(targets.shape)}; a target per joint is what the "
            "coding is undone for"
        )


def _arm_scale(term: object) -> float:
    scale = getattr(term, "scale", 1.0)
    if not isinstance(scale, (int, float)):
        raise ValueError(
            f"the arm action term's scale is {scale!r} and this maps "
            "one number for every arm joint; a per-joint scale is keyed "
            "by joint expression, which is the manager's own name "
            "matching (tasks.cfg.ActionsCfg)"
        )
    return float(scale)
