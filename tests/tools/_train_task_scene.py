"""The synthetic dataset, the model files and the tool runs every case in this directory states the same way.

`tests/tools/test_train_task.py` and the two files beside it each run the training tool on a scene of their own, so
the few things all of them build identically live here rather than being restated - the one-armed robot and the episode
whose observation determines its action, the three datasets the HDF5 and LeRobot copies are written from, the
hand-written model files, and the ``main`` invocations that run the tool on them at a size that fits in a test.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Episode,
    ObservationBlock,
    RobotSpec,
    build_dataset,
    write_dataset,
)
from tools.train_task import main


_STEPS = 24
_OBSERVATION = 5
_ACTION = 3
"""Two arm joints and the gripper command: the commanded side of a joint-space dataset is the joints *and* the channel."""
_SPEC_HASH = "deadbeefdeadbeef"
_TASK_ID = "OSL-Test-v0"
_BLOCKS = (
    ObservationBlock(name="policy.joint_pos_rel", channels=("policy.joint_pos_rel.0", "policy.joint_pos_rel.1")),
    ObservationBlock(
        name="policy.joint_vel_rel",
        channels=("policy.joint_vel_rel.0", "policy.joint_vel_rel.1", "policy.joint_vel_rel.2"),
    ),
)
"""Two terms of **one** group, three channels on one of them: the naming rule and the key-prefix rule are both about a
group's terms, so the fixture has to be one group to exercise either."""


def _robot() -> RobotSpec:
    """Returns a one-armed robot with two joints and one gripper command channel."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("j0", "j1"),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body="hand",
            ),
        ),
    )


def _episode(index: int, seed: int) -> Episode:
    """Returns one synthetic episode whose observation determines its action, so the task is learnable."""
    rng = np.random.default_rng(seed)
    observation = rng.normal(0.0, 0.3, (_STEPS, _OBSERVATION)).astype(np.float32)
    joints = observation[:, :2] + 0.5
    return Episode(
        index=index,
        arm_count=1,
        state_joint=joints.astype(np.float32),
        state_gripper=np.full((_STEPS, 2), 0.02, dtype=np.float32),
        action_joint=(joints + 0.01).astype(np.float32),
        action_gripper=np.zeros((_STEPS, 1), dtype=np.float32),
        fps=30.0,
        observation=observation,
        observation_blocks=_BLOCKS,
        task="test",
        success=True,
    )


def _dataset(tmp_path: Path, representation: ActionRepresentation = ActionRepresentation.ABSOLUTE) -> Path:
    """Writes a three-episode dataset and returns the path a reader should be given."""
    dataset = build_dataset(
        [_episode(index, index + 1) for index in range(3)],
        _robot(),
        ActionSpace.JOINT,
        representation,
        chunk_size=4,
        source={"spec_hash": _SPEC_HASH, "task_id": _TASK_ID, "run": "a-collect-run"},
    )
    written = write_dataset(dataset, tmp_path / "dataset", "hdf5")
    assert isinstance(written, Path)
    return written.parent


def _trapped(tmp_path: Path) -> Path:
    """Writes two episodes whose actions are *different* functions of the same observation.

    The tool-level form of ``policy.train``'s trap fixture, and it exists for the same reason: one of the two is held
    out and one is fitted, so a run that keeps training loses ground on the held-out half and its best epoch is an
    early one. Only then is the last epoch's model a *different* model from the best's, which is the case the second
    checkpoint is written for.
    """
    episodes = [_episode(index, index + 1) for index in range(2)]
    second = episodes[1]
    episodes[1] = replace(second, action_joint=-second.action_joint)
    dataset = build_dataset(
        episodes,
        _robot(),
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        chunk_size=4,
        source={"spec_hash": _SPEC_HASH, "task_id": _TASK_ID, "run": "a-collect-run"},
    )
    written = write_dataset(dataset, tmp_path / "trapped", "hdf5")
    assert isinstance(written, Path)
    return written.parent


_FRAME_HEIGHT, _FRAME_WIDTH = 32, 40
"""Frame size of the visual fixture: 32 is ``resnet18``'s own stride, and smaller has no feature map."""


_ACT_MODEL = (
    "model: act\nchunk_size: 4\nhidden_dim: 8\ndim_feedforward: 16\nencoder_layers: 1\ndecoder_layers: 1\n"
    "nheads: 2\nlatent_dim: 2\ndropout: 0.0\n"
)
"""This fixture's model at ACT's size: the flags ``_train`` writes out, in the file's own vocabulary."""


_DP_MODEL = (
    "model: dp\nchunk_size: 4\ndiffusion_steps: 8\ninference_steps: 8\n"
    "denoiser: {name: vit, width: 16, heads: 4}\n"
)
"""The same fixture as Diffusion Policy with a transformer denoiser, which is the shape ``_train_dp`` writes."""


_WRIST = "sensors:\n  cameras: [wrist]\n"
"""The one-view sensor block: which camera a model reads, which is a file's statement and no flag's."""


def _framed(tmp_path: Path) -> Path:
    """Writes the same three episodes as a **LeRobot** copy, which is the format that carries the frames.

    The frames are the renderer's own dtype — ``uint8`` — and their bytes say which step they are, so the picture a
    batch holds is checkable rather than merely shaped.
    """
    episodes = []
    for index in range(3):
        episode = _episode(index, index + 1)
        pixels = np.zeros((_STEPS, _FRAME_HEIGHT, _FRAME_WIDTH, 3), dtype=np.uint8)
        pixels[..., 0] = np.arange(_STEPS)[:, None, None]
        pixels[..., 1] = index
        episodes.append(replace(episode, video={"wrist": pixels}))
    dataset = build_dataset(
        episodes,
        _robot(),
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        chunk_size=4,
        source={"spec_hash": _SPEC_HASH, "task_id": _TASK_ID, "run": "a-collect-run"},
    )
    written = write_dataset(dataset, tmp_path / "frames", "lerobot")
    return written if written.is_dir() else written.parent


def _framed_pair(tmp_path: Path) -> Path:
    """Writes the same three episodes as a LeRobot copy that carries **two** views, in the collection's own order.

    The third byte of every pixel is the view's slot, so the frames of the two cameras are distinguishable rather than
    merely shaped - which is what a test that reads one of them needs.
    """
    episodes = []
    for index in range(3):
        episode = _episode(index, index + 1)
        video = {}
        for slot, view in enumerate(("wrist", "scene")):
            pixels = np.zeros((_STEPS, _FRAME_HEIGHT, _FRAME_WIDTH, 3), dtype=np.uint8)
            pixels[..., 0] = np.arange(_STEPS)[:, None, None]
            pixels[..., 1] = index
            pixels[..., 2] = slot
            video[view] = pixels
        episodes.append(replace(episode, video=video))
    dataset = build_dataset(
        episodes,
        _robot(),
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        chunk_size=4,
        source={"spec_hash": _SPEC_HASH, "task_id": _TASK_ID, "run": "a-two-camera-collect-run"},
    )
    written = write_dataset(dataset, tmp_path / "pair", "lerobot")
    return written if written.is_dir() else written.parent


def _train(
    tmp_path: Path, dataset: Path, *extra: str, budget: tuple[str, ...] = ("--epochs", "2")
) -> int:
    """Runs the tool on a dataset, at a size that fits in a test.

    Args:
        tmp_path: Where the run directory goes.
        dataset: The dataset to train on.
        extra: Further command-line arguments.
        budget: How long to train, as the flag pair that states it - two epochs unless a test states a ``--steps``
            budget instead, which the parser makes mutually exclusive with ``--epochs``.

    Returns:
        The tool's exit code.
    """
    return main(
        [
            "--dataset",
            str(dataset),
            "--batch-size",
            "4",
            "--chunk",
            "4",
            "--hidden-dim",
            "8",
            "--dim-feedforward",
            "16",
            "--enc-layers",
            "1",
            "--dec-layers",
            "1",
            "--nheads",
            "2",
            "--latent-dim",
            "2",
            "--dropout",
            "0.0",
            "--device",
            "cpu",
            "--validation-fraction",
            "0.34",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "smoke",
            *budget,
            *extra,
        ]
    )


def _run_dir(tmp_path: Path) -> Path:
    """Returns the single run directory the tool wrote."""
    return next((tmp_path / "runs" / _TASK_ID).glob("*_smoke"))


def _train_dp(
    tmp_path: Path, dataset: Path, *extra: str, budget: tuple[str, ...] = ("--epochs", "2")
) -> int:
    """Runs the tool as a Diffusion Policy: the shared flags and the model's own, and none of ACT's.

    ``_train`` cannot be reused for this: it states ACT's architecture, and a run that states one model's settings under
    the other is refused (which is itself a test below). So the two helpers are the two models, and the difference
    between them is the point.
    """
    return main(
        [
            "--dataset",
            str(dataset),
            "--model",
            "dp",
            "--batch-size",
            "4",
            "--chunk",
            "4",
            "--hidden-dim",
            "16",
            "--diffusion-steps",
            "8",
            "--diffusion-inference-steps",
            "8",
            "--device",
            "cpu",
            "--validation-fraction",
            "0.34",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "smoke",
            *budget,
            *extra,
        ]
    )


def _model_file(
    tmp_path: Path, body: str = "", *, model: str = _ACT_MODEL, name: str = "model.yml"
) -> Path:
    """Writes a model file the size of this fixture's model: the architecture and nothing that is the dataset's.

    ``model`` is the sheet the file starts from and ``body`` what it adds, so a test states the one thing it is about —
    a sensor block, a pre-norm, the other model — and nothing else.
    """
    path = tmp_path / name
    path.write_text(model + body, encoding="utf-8")
    return path


def _train_file(tmp_path: Path, dataset: Path, model: Path, *extra: str) -> int:
    """Runs the tool on a model *file*: no architecture flag may be passed beside it, so this names none."""
    return main(
        [
            "--dataset", str(dataset),
            "--model-config", str(model),
            "--batch-size", "4",
            "--device", "cpu",
            "--validation-fraction", "0.34",
            "--run-root", str(tmp_path / "runs"),
            "--tag", "smoke",
            "--epochs", "1",
            *extra,
        ]
    )
