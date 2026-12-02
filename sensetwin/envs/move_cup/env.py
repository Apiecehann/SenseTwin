"""The move-cup environment: three cups and the cup family's own reset sampling.

Everything here that is not about cups is :class:`tasks.env.ManipulationTaskEnv`'s and is not repeated: the device
arrays the MDP reads, the robot settle that measures the pose the plant's servo actually holds, the episode record and
the reset chain are the same for every manipulation task in this project. What this file states is the cup family's
half — its three slots, where they are parked while the plant settles, and the sampling that decides which cup moves,
which one it goes beside, and on which side.
"""

from __future__ import annotations

import torch

from sensetwin.sim.backends import ManagerBasedEnvWarp
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.move_cup.assets import CONTACT_DIMENSION_BODIES, CUP_ASSET_NAMES, HYDROELASTIC_BODIES, CupSpawnMode, cup_spawn_z
from sensetwin.envs.move_cup.reset import sample_cup_layout, sample_task_assignment
from sensetwin.envs.move_cup.task import MoveCupTask

__all__ = ["CUP_PARK_X", "CUP_PARK_Y", "MoveCupEnv"]

CUP_PARK_X: tuple[float, ...] = (0.60, 0.73, 0.86)
"""Longitudinal positions the cups are parked at while the plant settles, one per cup, in slot order [m].

Staggered by 0.13 m, which is what keeps the success predicate from latching (:data:`CUP_PARK_Y`), and placed so that
each of them sits at least :data:`~tasks.env.PARK_WORKSPACE_MARGIN` inside the workspace bound the drop check watches —
on *every* cup rather than on the one that is a target today, because the target is sampled per episode.
"""

CUP_PARK_Y: float = 0.30
"""Lateral position the cups are parked at while the plant settles [m].

On the table, so they rest instead of falling; inside :func:`tasks.mdp.terminations.object_dropped`'s one-metre
workspace by :data:`~tasks.env.PARK_WORKSPACE_MARGIN`, because a termination during the measurement would reset the scene
mid-settle and put the cups back under the settling arm; clear of the arm, whose excursion between its reset pose and its
hold pose is measured at ``x`` 0.32-0.39 m and ``|y| < 0.03 m``; and **staggered in x**, because the settle is ~140
steps of a 30-step success latch and three cups in a row would otherwise satisfy it — same height, upright, released, at
rest, and ``|dx|`` inside the tolerance is exactly what "placed beside the reference cup" looks like.
"""


class MoveCupEnv(ManipulationTaskEnv):
    """Franka move-cup task on the warp-first manager workflow; see :mod:`tasks.env` for the shared machinery."""

    task_class = MoveCupTask
    object_names = CUP_ASSET_NAMES
    hydroelastic_bodies = HYDROELASTIC_BODIES
    contact_dimension_bodies = CONTACT_DIMENSION_BODIES

    def _park_poses(self) -> torch.Tensor:
        """Returns the cups' park positions in the environment frame [m], shape ``(3, 3)``, in slot order.

        Returns:
            The park positions, at the spawned object's own origin height.
        """
        z = float(cup_spawn_z(CupSpawnMode(self.cfg.cup_spawn_mode)))
        return torch.tensor(
            [[CUP_PARK_X[slot % len(CUP_PARK_X)], CUP_PARK_Y, z] for slot in range(len(self.object_names))],
            dtype=torch.float32,
        )

    def _resample_task(self, env_ids) -> None:
        """Resamples the cup layout and the per-environment task assignment.

        Args:
            env_ids: Environments to resample.
        """
        ids = torch.as_tensor(env_ids, dtype=torch.int64, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return

        cfg = self.cfg
        layout = sample_cup_layout(
            num_envs=int(ids.numel()),
            device=self.device,
            noise=float(cfg.cup_reset_xy_noise),
            min_distance=float(cfg.cup_min_reset_xy_distance),
            max_attempts=int(cfg.cup_max_reset_attempts),
            spawn_mode=CupSpawnMode(cfg.cup_spawn_mode),
        )
        assignment = sample_task_assignment(
            num_envs=int(ids.numel()),
            device=self.device,
            target_cup=str(cfg.target_cup),
            reference_cup=str(cfg.reference_cup),
            placement_side=str(cfg.placement_side),
        )

        n = int(ids.numel())
        local = torch.cat([layout.local_xy, layout.z.view(1, -1, 1).expand(n, -1, -1)], dim=-1)  # (n, num_cups, 3)
        self._write_object_poses(local, ids)

        # Python-side writes into the torch mirrors are visible to the kernels through the zero-copy warp views.
        self._target_slot_torch[ids] = assignment.target_slot.to(torch.int32)
        self._reference_slot_torch[ids] = assignment.reference_slot.to(torch.int32)
        self._side_sign_torch[ids] = assignment.side_sign
        rows = torch.arange(n, device=self.device)
        self._reference_pos_torch[ids] = local[rows, assignment.reference_slot.long(), :] + self.scene.env_origins[ids]
        self._hold_torch[ids] = 0
        self._first_success_torch[ids] = -1
        self._step_count_torch[ids] = 0


def _assert_warp_env_base() -> None:
    """Fails loudly at import time if the environment base is not the warp-first one."""
    if not issubclass(MoveCupEnv, ManagerBasedEnvWarp):
        raise RuntimeError("MoveCupEnv must derive from the warp-first ManagerBasedEnvWarp")


_assert_warp_env_base()
