"""The cube-in-plate environment: two objects, one goal, and the shared manipulation machinery.

Almost nothing is here, and that is the point of :class:`tasks.env.ManipulationTaskEnv`: the robot settle, the park, the
episode bookkeeping, the device arrays and the reset chain are the same for every manipulation task in this project, so
this file is the family's *sampling* — where the cube and the plate are — and the two slot indices that say which object
is which.
"""

from __future__ import annotations

import torch

from sensetwin.envs.cube_plate.assets import CONTACT_DIMENSION_BODIES, CUBE_HALF_HEIGHT, HYDROELASTIC_BODIES, OBJECT_NAMES, plate_spawn_z
from sensetwin.envs.cube_plate.reset import sample_layout
from sensetwin.envs.cube_plate.task import CubePlateTask
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.kit import TABLE_HEIGHT

__all__ = ["CUBE_SLOT", "PLATE_SLOT", "CubePlateEnv"]

CUBE_SLOT: int = 0
"""Slot index of the cube, the object that moves [:attr:`tasks.cube_plate.assets.OBJECT_NAMES`'s order]."""

PLATE_SLOT: int = 1
"""Slot index of the plate, the object it moves onto."""

PARK_XY: tuple[tuple[float, float], ...] = ((0.73, 0.30), (0.86, 0.30))
"""Where the two objects are parked while the plant settles, in slot order [m, env frame].

The far side of the table, off the arm's path: the arm's excursion between its reset pose and its hold pose is measured
at ``x`` 0.32-0.39 m and ``|y| < 0.03`` (Module 04), so 0.73-0.86 m with ``y`` 0.30 is clear of it. Both sit at least
:data:`~tasks.env.PARK_WORKSPACE_MARGIN` inside the drop check's workspace bound, which is the rule every park meets
(``tests/tasks/test_park.py``); at 0.85 and 0.98 the plate met the table's edge with 0.12 m to spare but the bound with
0.02 m. The two are 13 cm apart, which is more than the cube's half diagonal plus the plate's radius (11.7 cm), so they
do not touch; and the pair cannot satisfy the success predicate while parked — the cube is 13 cm from the plate's axis
against a 3.3 cm footprint — so a settle cannot latch a success it did not earn. The plate's own rim stays on the table
(``0.86 + 0.075 < 1.1`` and ``0.30 + 0.075 < 0.40``).
"""


class CubePlateEnv(ManipulationTaskEnv):
    """A Franka picking one cube up and setting it on the plate, on the warp-first manager workflow.

    The task env contract (see :mod:`tasks.mdp.state`) is the shared one: ``object_names``, ``object_pose_warps()``,
    ``object_vel_warps()``, ``target_slot_wp``, ``reference_slot_wp``, ``side_sign_wp``, ``reference_reset_pos_wp``,
    ``success_hold_wp``, ``first_success_step_wp``, ``step_count_wp``, ``finger_joint_ids_wp``, ``ee_body_id``.
    """

    task_class = CubePlateTask
    object_names = OBJECT_NAMES
    object_slots = ("cube", "plate", "plate")
    """The MDP's three slot arrays: the plate twice, because a task with two objects still has three slots.

    Nothing selects slot 2 — :data:`CUBE_SLOT` is 0 and :data:`PLATE_SLOT` is 1 for every environment — so this costs one
    array reference and no step time, and it is what lets both families run the same terms. See
    :mod:`tasks.mdp.state`.
    """
    hydroelastic_bodies = HYDROELASTIC_BODIES
    contact_dimension_bodies = CONTACT_DIMENSION_BODIES

    def _park_poses(self) -> torch.Tensor:
        """Returns the objects' park positions in the environment frame [m], shape ``(2, 3)``, in slot order.

        Returns:
            The park positions, at each object's own spawn height.
        """
        return torch.tensor(
            [
                [PARK_XY[CUBE_SLOT][0], PARK_XY[CUBE_SLOT][1], TABLE_HEIGHT + CUBE_HALF_HEIGHT],
                [PARK_XY[PLATE_SLOT][0], PARK_XY[PLATE_SLOT][1], plate_spawn_z()],
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def _resample_task(self, env_ids) -> None:
        """Draws the plate's side and both objects' positions, and writes the per-environment task state.

        Args:
            env_ids: Environments to resample.
        """
        ids = torch.as_tensor(env_ids, dtype=torch.int64, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return

        cfg = self.cfg
        layout, assignment = sample_layout(
            num_envs=int(ids.numel()),
            device=self.device,
            placement_side=str(cfg.placement_side),
            cube_noise=float(cfg.cube_reset_xy_noise),
            plate_noise=float(cfg.plate_reset_xy_noise),
            plate_offset=float(cfg.plate_offset_y),
            min_plate_offset=float(cfg.min_plate_offset_y),
        )

        n = int(ids.numel())
        local = torch.cat([layout.local_xy, layout.z.view(1, -1, 1).expand(n, -1, -1)], dim=-1)  # (n, 2, 3)
        self._write_object_poses(local, ids)

        # Python-side writes into the torch mirrors are visible to the kernels through the zero-copy warp views.
        self._target_slot_torch[ids] = CUBE_SLOT
        self._reference_slot_torch[ids] = PLATE_SLOT
        self._side_sign_torch[ids] = assignment.side_sign
        # The goal is the point the cube's **origin** belongs at on the plate — the plate's axis, ``place_z_offset``
        # above the plate's own origin — because that is what the controller drives to, what the reward is shaped
        # against and what the policy is handed. The success predicate reads the plate's live pose instead, because a
        # placement is judged against where the plate *is*; see `tasks.cube_plate.success`.
        self._reference_pos_torch[ids] = (
            local[:, PLATE_SLOT, :] + self.scene.env_origins[ids] + torch.tensor(
                [0.0, 0.0, float(getattr(cfg, "place_z_offset", 0.0))], dtype=torch.float32, device=self.device
            )
        )
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0
