"""The fake environment the controller cases in this directory stand in front of, and nothing else.

A controller may rely on a handful of attributes and nothing else, so the minimum is stated once here and the case
files import it rather than each restating it. Every case mutates the instance it builds, so this is a module of
values and classes beside the cases rather than a `conftest.py` fixture.
"""

from __future__ import annotations

from typing import Any

import torch


CUP_NAMES = ("cup_yellow", "cup_green", "cup_blue")


class _FakeCupData:
    """Stands in for the asset's data container (``body_link_pose_w.torch``)."""

    def __init__(self, positions: torch.Tensor, quaternion: torch.Tensor | None = None) -> None:
        self.body_link_pose_w = self
        self._positions = positions
        # Newton's native pose buffer uses xyzw.
        if quaternion is None:
            quaternion = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        self._quaternion = quaternion

    @property
    def torch(self) -> torch.Tensor:
        """Returns an ``(num_envs, 1, 7)`` pose tensor, like the real accessor."""
        quat = self._quaternion.reshape(1, 1, 4).expand(self._positions.shape[0], 1, 4)
        return torch.cat([self._positions.unsqueeze(1), quat], dim=-1)


class _FakeCup:
    """Records the writes a controller performs on one cup."""

    def __init__(
        self, live_position: tuple[float, float, float], num_envs: int, quaternion: torch.Tensor | None = None
    ) -> None:
        self.pose_writes: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.velocity_writes: list[tuple[torch.Tensor, torch.Tensor]] = []
        rows = torch.tensor([live_position], dtype=torch.float32).repeat(num_envs, 1)
        self.data = _FakeCupData(rows, quaternion)

    def write_root_link_pose_to_sim_index(self, *, root_pose: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.pose_writes.append((root_pose.clone(), env_ids.clone()))

    def write_root_link_velocity_to_sim_index(self, *, root_velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.velocity_writes.append((root_velocity.clone(), env_ids.clone()))


class _FakeActionManager:
    total_action_dim = 8

    def get_term(self, name: str) -> Any:
        """Returns the action term a controller asks for by name; the close reads its two width endpoints."""
        assert name == "gripper_action", f"a controller asked for {name!r}"
        return _FakeGripperAction()


class _FakeCfg:
    goal_gap = 0.10


class _FakeCfgWithGraspHeight(_FakeCfg):
    grasp_z_offset = 0.045


class _FakeCfgWithSideHeight(_FakeCfg):
    """A task that declares the height a side grasp closes at; see ``MoveCupCfg.side_grasp_height``."""

    grasp_approach = "side"
    side_grasp_height = 0.045


class _FakeCfgWithPlaceHeight(_FakeCfg):
    """A task whose goal is a raised surface; see ``tasks.cfg.ManipulationTaskCfg.place_z_offset``."""

    place_z_offset = 0.034


class _FakeEnv:
    """The minimum a controller may rely on."""

    def __init__(self, num_envs: int = 3) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.cfg = _FakeCfg()
        self.action_manager = _FakeActionManager()
        self.object_names = CUP_NAMES
        self.reference_reset_pos = torch.tensor(
            [[0.36, 0.00, 0.045], [0.48, 0.00, 0.045], [0.60, 0.00, 0.045]], dtype=torch.float32
        )
        self.side_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32)
        self._target_slot = torch.tensor([0, 1, 2], dtype=torch.int64)
        self._reference_slot = torch.tensor([2, 0, 1], dtype=torch.int64)
        # Live poses differ slightly from the captured reset positions, as they do after settling.
        live = {
            "cup_yellow": (0.36, 0.00, 0.0438),
            "cup_green": (0.48, 0.00, 0.0438),
            "cup_blue": (0.60, 0.00, 0.0438),
        }
        self.scene = {name: _FakeCup(live[name], num_envs) for name in CUP_NAMES}

    @property
    def target_slot(self) -> torch.Tensor:
        return self._target_slot

    @property
    def reference_slot(self) -> torch.Tensor:
        return self._reference_slot


class _FakeGripperAction:
    """The action term the close reads its two endpoints from."""

    open_width = 0.040
    closed_width = 0.028


class _FakeCfgWithPress(_FakeCfg):
    """A task that publishes where the object's surface is, as ``MoveCupCfg`` does."""

    grasp_press = 0.002


class _FakeEnvWithGripper(_FakeEnv):
    """``_FakeEnv`` plus the two contact channels the close is the only consumer of."""

    def __init__(self, num_envs: int = 1) -> None:
        super().__init__(num_envs)
        self.cfg = _FakeCfgWithPress()
        self.forces = torch.zeros((num_envs, 2), dtype=torch.float32)
        self.palms = torch.zeros((num_envs, 1), dtype=torch.float32)

    def jaw_forces(self) -> torch.Tensor:
        return self.forces

    def hand_forces(self) -> torch.Tensor:
        return self.palms


STEP_ABS = 1e-7
"""Absolute tolerance for comparing a commanded width step [m]; see :func:`_close_step`."""
