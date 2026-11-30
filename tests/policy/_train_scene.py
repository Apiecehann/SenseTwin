"""The deterministic learning task every case in this tier is built from: a robot, episodes, samples, a tiny ACT.

`tests/policy/test_train.py` and the four files beside it split the tier by subject, and the scene all of them state
the same way lives here rather than being restated — the two-joint robot, an episode whose observation opens with the
target it must report and whose action repeats it over the chunk, the samples gathered from those episodes, and the
smallest ACT the tier trains.
"""

from __future__ import annotations

import numpy as np
import torch

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Episode,
    ObservationBlock,
    RobotSpec,
    build_dataset,
)
from policy.act import ACTConfig, ACTPolicy
from policy.data import Samples, samples_from


_JOINTS = ("j0", "j1")
_ACTION_DIM = 3
"""Two joints and one gripper command, so the action is the observation's first three channels repeated."""
_OBSERVATION_BLOCKS = (
    ObservationBlock(name="policy.target", channels=("policy.target.0", "policy.target.1", "policy.target.2")),
    ObservationBlock(name="policy.noise", channels=("policy.noise.0", "policy.noise.1")),
)
_EPISODES = 8
_FRAMES = 12
_CHUNK = 4
_BATCH = 16
_LEARNING_RATE = 1e-2
_TRAIN_EPOCHS = 30
_RESTORE_EPOCHS = 20
_TRAP = -5.0
"""The validation half's actions are this multiple of the training mapping, so learning the task makes it worse."""


def _robot() -> RobotSpec:
    """Returns a one-armed two-joint robot with a gripper, so the action is two joints and one command."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=_JOINTS,
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("grip",),
            ),
        ),
    )


def _episode(index: int, length: int, target: np.ndarray, seed: int) -> Episode:
    """Builds one episode whose observation opens with *target* and whose action is *target* on every frame."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1.0, 1.0, (length, 2)).astype(np.float32)
    return Episode(
        index=index,
        arm_count=1,
        state_joint=rng.uniform(-1.0, 1.0, (length, len(_JOINTS))).astype(np.float32),
        state_gripper=np.abs(rng.uniform(0.0, 0.04, (length, 2))).astype(np.float32),
        action_joint=np.tile(target[: len(_JOINTS)].astype(np.float32), (length, 1)),
        action_gripper=np.tile(target[len(_JOINTS) :].astype(np.float32), (length, 1)),
        observation=np.concatenate([np.tile(target, (length, 1)), noise], axis=1).astype(np.float32),
        observation_blocks=_OBSERVATION_BLOCKS,
        task="report the target",
    )


def _samples(episodes: int = _EPISODES, frames: int = _FRAMES, *, seed: int = 3) -> Samples:
    """Builds the training frames: one constant target per episode, and an action that repeats it over the chunk."""
    rng = np.random.default_rng(seed)
    targets = rng.uniform(-1.0, 1.0, (episodes, _ACTION_DIM)).astype(np.float32)
    rows = [_episode(index, frames, targets[index], seed + index) for index in range(episodes)]
    dataset = build_dataset(rows, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, chunk_size=_CHUNK)
    return samples_from(dataset, observation_keys=("policy",), chunk_size=_CHUNK)


def _config(samples: Samples) -> ACTConfig:
    """Returns the tiny ACT every test here trains: one encoder and one decoder layer, and no dropout."""
    return ACTConfig(
        observation_dim=samples.observation_dim,
        action_dim=samples.action_dim,
        chunk_size=samples.chunk_size,
        hidden_dim=32,
        nheads=2,
        dim_feedforward=32,
        encoder_layers=1,
        decoder_layers=1,
        latent_dim=4,
        dropout=0.0,
        kl_weight=1.0,
    )


def _policy(samples: Samples, *, seed: int = 0) -> ACTPolicy:
    """Returns an untrained policy whose normaliser is the samples' own statistics."""
    torch.manual_seed(seed)
    return ACTPolicy(
        _config(samples),
        samples.normalizer(),
        groups=("policy",),
        observation_names=samples.observation_names,
        action_names=samples.action_names,
    )
