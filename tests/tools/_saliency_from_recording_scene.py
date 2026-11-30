"""The recording, the checkpoint and the frames both saliency test files are built from.

`tests/tools/test_saliency_from_recording.py` and the picture file beside it each build their own scene, so the few
things both state the same way live here rather than being restated: the two observation blocks and the five named
columns a checkpoint reads, the small ACT model whose identity names them, the recording that holds several trials of
one environment with its frames and its plan, and the frames whose every environment, row and column differ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")

torch = pytest.importorskip("torch")

from export.episode import ArmSpec, ObservationBlock, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from policy.act import ACTConfig, ACTPolicy  # noqa: E402
from policy.checkpoint import CheckpointIdentity, save_checkpoint  # noqa: E402
from policy.normalize import Normalizer  # noqa: E402
from recording import ENCODING_RAW, RunRecorder  # noqa: E402
from recording.schema import ROLE_DIAGNOSTIC, SCOPE_RECORDED, ChannelSpec, EpisodeEvent  # noqa: E402
from runtime.diagnostics import PLAN_PREFIX  # noqa: E402


HEIGHT, WIDTH = 64, 64
"""A frame the default ResNet reads into a 2x2 grid: the smallest one the encoder tier is exercised at."""

ENVS = 2
JOINTS = 3
FINGERS = 2
CHUNK = 4
"""Two environments, so "one world's frames are not another's" is a statement this file can make."""

BLOCKS = (
    ObservationBlock(name="policy.joint_pos_rel", channels=tuple(f"policy.joint_pos_rel.{i}" for i in range(JOINTS))),
    ObservationBlock(
        name="policy.gripper_joint_pos", channels=tuple(f"policy.gripper_joint_pos.{i}" for i in range(FINGERS))
    ),
)
"""The observation a checkpoint reads: two blocks and five named columns, in a recording's own vocabulary."""

OBSERVATION_NAMES = tuple(name for block in BLOCKS for name in block.channels)
ACTION_NAMES = tuple(f"arm.panda_joint{i}" for i in range(JOINTS)) + ("arm.gripper",)


# ------------------------------------------------------------------ the scene a recording is built from


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=tuple(f"panda_joint{i}" for i in range(JOINTS)),
                gripper_joint_names=tuple(f"finger{i}" for i in range(FINGERS)),
                gripper_command_names=("gripper",),
            ),
        ),
    )


def _observation(step: int, envs: int = ENVS) -> np.ndarray:
    """One row of observation: every column distinguishable, and moving with the step."""
    ramp = np.arange(envs * len(OBSERVATION_NAMES), dtype=np.float32).reshape(envs, len(OBSERVATION_NAMES))
    return ramp * 0.01 + step * 0.1


def _step(step: int, *, envs: int = ENVS) -> BatchStep:
    return BatchStep(
        env_ids=np.arange(envs, dtype=np.int64),
        joint_position=np.arange(envs * JOINTS, dtype=np.float32).reshape(envs, JOINTS) + step * 0.5,
        gripper_position=np.arange(envs * FINGERS, dtype=np.float32).reshape(envs, FINGERS) + step * 0.25,
        action_joint=np.arange(envs * JOINTS, dtype=np.float32).reshape(envs, JOINTS) + step * 0.125,
        action_gripper=np.full((envs, 1), step * 0.75, dtype=np.float32),
        observation=_observation(step, envs),
        observation_blocks=BLOCKS,
    )


def _frame(step: int, *, envs: int = ENVS) -> np.ndarray:
    """Frames whose every environment, row and column differ, and which steps apart."""
    frame = np.zeros((envs, HEIGHT, WIDTH, 3), dtype=np.uint8)
    rows = np.arange(HEIGHT)[:, None]
    columns = np.arange(WIDTH)[None, :]
    for env in range(envs):
        frame[env, :, :, 0] = (rows * 3 + step * 2 + env) % 256
        frame[env, :, :, 1] = (columns * 2 + env * 11 + step) % 256
        frame[env, :, :, 2] = (30 + step * 7 + env * 5) % 256
    return frame


def _policy(names: tuple[str, ...], cameras: tuple[str, ...]) -> ACTPolicy:
    config = ACTConfig(
        observation_dim=max(1, len(names)),
        action_dim=len(ACTION_NAMES),
        chunk_size=CHUNK,
        hidden_dim=8,
        nheads=2,
        dim_feedforward=16,
        encoder_layers=1,
        decoder_layers=1,
        latent_dim=2,
        dropout=0.0,
        cameras=cameras,
    )
    normalizer = Normalizer(
        torch.zeros(max(1, len(names))),
        torch.ones(max(1, len(names))),
        torch.zeros(len(ACTION_NAMES)),
        torch.ones(len(ACTION_NAMES)),
    )
    return ACTPolicy(
        config,
        normalizer,
        groups=("policy",),
        observation_names=names,
        action_names=ACTION_NAMES,
    )


def _checkpoint(
    root: Path, *, cameras: tuple[str, ...] = ("wrist", "scene"), names: tuple[str, ...] = OBSERVATION_NAMES
) -> Path:
    """Writes a checkpoint whose identity names the channels a recording has to hold for it to be readable."""
    return save_checkpoint(
        root / "policy.pt",
        _policy(names, cameras),
        identity=CheckpointIdentity(
            spec_hash="unit-hash",
            task_id="unit",
            groups=("policy",),
            observation_names=names,
            action_names=ACTION_NAMES,
            space="joint",
            representation="absolute",
            chunk_size=CHUNK,
            fps=30.0,
            cameras=cameras,
        ),
    )


def _plan_channels(*, cursor: bool) -> tuple[ChannelSpec, ...]:
    """The plan diagnostic's two channels: what the model answered, and which row of it a step came from."""
    channels = [
        ChannelSpec(
            path=f"{PLAN_PREFIX}/action",
            name="plan.action",
            role=ROLE_DIAGNOSTIC,
            width=CHUNK * len(ACTION_NAMES),
            scope=SCOPE_RECORDED,
        )
    ]
    if cursor:
        channels.append(
            ChannelSpec(
                path=f"{PLAN_PREFIX}/cursor",
                name="plan.cursor",
                role=ROLE_DIAGNOSTIC,
                width=1,
                names=("step_in_chunk",),
                scope=SCOPE_RECORDED,
            )
        )
    return tuple(channels)


def _event(*, env: int = 0, index: int = 1, length: int, success: bool = True, seed: int = 21) -> EpisodeEvent:
    return EpisodeEvent(
        env_id=env,
        index=index,
        length=length,
        success=success,
        extra={"seed": seed, "trial": index - 1, "terminated": False},
    )


def _recording(
    root: Path,
    *,
    checkpoint: Path | None = None,
    rows: int = 6,
    closes: tuple[EpisodeEvent, ...] | None = None,
    cursors: list[int] | None = None,
    plans: np.ndarray | None = None,
    frame_envs: int = ENVS,
    env_index: int = 0,
    name: str = "recording.rrd",
    at: dict[int, tuple[EpisodeEvent, ...]] | None = None,
) -> Path:
    """Writes a small recording of the observation, the frames and the plan, and returns its path.

    ``at`` closes episodes after that many rows have been logged, which is what makes a recording hold *two* trials in
    one environment — the case a step that belongs to another trial is refused for.
    """
    root.mkdir(parents=True, exist_ok=True)
    identity = {"run": "unit-saliency", "task_id": "unit", "plant": "high-pd", "spec_hash": "unit-hash"}
    if checkpoint is not None:
        identity["checkpoint"] = str(checkpoint)
    recorder = RunRecorder(
        root / name,
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        observation_blocks=BLOCKS,
        cameras={"wrist": ("rgb",), "scene": ("rgb",)},
        env_index=env_index,
        frame_envs=frame_envs,
        frame_encoding=ENCODING_RAW,
        identity=identity,
        diagnostics=_plan_channels(cursor=cursors is not None) if (cursors is not None or plans is not None) else (),
    )
    for step in range(rows):
        recorder.log_row(_step(step))
        recorder.log_cameras({view: _frame(step) for view in ("wrist", "scene")})
        if cursors is not None or plans is not None:
            values: dict[str, np.ndarray] = {}
            if plans is not None:
                values[f"{PLAN_PREFIX}/action"] = plans[step]
            if cursors is not None:
                values[f"{PLAN_PREFIX}/cursor"] = np.asarray([cursors[step]], dtype=np.float64)
            recorder.log_diagnostics(values)
        if at and step + 1 in at:
            recorder.log_episodes(list(at[step + 1]))
    if closes:
        recorder.log_episodes(list(closes))
    recorder.close()
    return root / name


def _built(tmp_path: Path, **kwargs) -> tuple[Path, Path]:
    """Writes a checkpoint and a recording that names it, and returns both paths."""
    checkpoint = _checkpoint(tmp_path, cameras=kwargs.pop("cameras", ("wrist", "scene")),
                             names=kwargs.pop("names", OBSERVATION_NAMES))
    recording = _recording(tmp_path, checkpoint=checkpoint, **kwargs)
    return recording, checkpoint
