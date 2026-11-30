"""Training with pictures: the frames a dataset holds, converted and handed to a ResNet per camera.

The observation already carries the target, so a case here that dropped the frames would still report a loss;
what these two measure is the image path, and the camera list — the model's input as much as the group list is,
and invisible to a shape check.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from export import ActionRepresentation, ActionSpace, build_dataset
from policy.act import ACTPolicy
from policy.checkpoint import CheckpointIdentity, CheckpointMismatch, load_policy, save_checkpoint
from policy.data import Samples, samples_from
from policy.train import fit

from _train_scene import _ACTION_DIM, _CHUNK, _config, _episode, _robot


# ------------------------------------------------------------------ training with pictures


_FRAME_HEIGHT, _FRAME_WIDTH = 32, 40
"""Frame size of the visual fixtures. 32 is ``resnet18``'s own stride: a smaller frame has no feature map."""


def _visual_samples(episodes: int = 4, frames: int = 6, views: tuple[str, ...] = ("wrist",)) -> Samples:
    """Returns the same learnable task, with frames attached whose red channel is the frame's own index.

    The pictures are not the signal — the observation already carries the target — so what is being measured here is the
    *path*: the frames a dataset holds, converted and handed to a ResNet per camera, on a task the model can learn.
    """
    rng = np.random.default_rng(3)
    targets = rng.uniform(-1.0, 1.0, (episodes, _ACTION_DIM)).astype(np.float32)
    rows = []
    for index in range(episodes):
        episode = _episode(index, frames, targets[index], 3 + index)
        video = {}
        for camera, view in enumerate(views):
            pixels = np.zeros((frames, _FRAME_HEIGHT, _FRAME_WIDTH, 3), dtype=np.uint8)
            pixels[..., 0] = np.arange(frames)[:, None, None]
            pixels[..., 1] = index
            pixels[..., 2] = camera
            video[view] = pixels
        rows.append(replace(episode, video=video))
    dataset = build_dataset(rows, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, chunk_size=_CHUNK)
    return samples_from(dataset, observation_keys=("policy",), cameras=views, chunk_size=_CHUNK)


def test_a_visual_act_trains_on_the_frames_a_dataset_holds(tmp_path) -> None:
    """The image path end to end: frames in, a checkpoint out, and an identity a run can be checked against.

    What proves the frames arrived is the *architecture*: a visual ACT has one ResNet per camera and refuses to run
    without an image tensor, so a loop that dropped them would raise rather than report a loss. What proves they were
    converted rather than passed as bytes is the run itself - a uint8 input is refused by the first convolution - so a
    finite history is the two halves of the image path meeting, and the gradient norm says the backbone is being
    trained rather than skipped.
    """
    samples = _visual_samples()
    assert samples.cameras == ("wrist",) and samples.frames.shape == (_FRAME_HEIGHT, _FRAME_WIDTH)

    torch.manual_seed(0)
    policy = ACTPolicy(
        replace(_config(samples), cameras=samples.cameras), samples.normalizer(), groups=("policy",)
    )
    assert policy.cameras == ("wrist",)

    report = fit(policy, samples, epochs=1, batch_size=4, device="cpu", restore_best=False)
    assert math.isfinite(report.last.train_loss)
    assert report.last.gradient_norm > 0.0, "a run whose backbone never moved is a run that never saw a picture"

    checkpoint = save_checkpoint(
        tmp_path / "visual.pt",
        policy,
        identity=CheckpointIdentity(
            spec_hash="deadbeefdeadbeef", task_id="OSL-Test-v0", groups=("policy",), cameras=samples.cameras
        ),
    )
    assert load_policy(checkpoint).cameras == ("wrist",)
    assert load_policy(checkpoint, cameras=("wrist",)).cameras == ("wrist",)
    # A run that observes more views than the model reads is the run a one-camera model of a two-camera collection is
    # evaluated in: the model's list is a selection out of the run's, so the run may be larger and never smaller.
    assert load_policy(checkpoint, cameras=("scene", "wrist")).cameras == ("wrist",)
    with pytest.raises(CheckpointMismatch, match="do not include"):
        load_policy(checkpoint, cameras=("scene",))
    with pytest.raises(CheckpointMismatch, match="do not include"):
        load_policy(checkpoint, cameras=())


def test_a_model_whose_cameras_are_not_the_samples_are_refused() -> None:
    """The camera list is the model's input as much as the group list is, and a shape check cannot see it.

    Every camera's frames are the same shape, so a model configured for ``wrist`` trained on ``scene``'s frames would
    fit, train and answer chunks of the right shape - reading the wrong pictures under the right name. The refusal is at
    the loop, where the two lists first meet.
    """
    samples = _visual_samples(views=("scene",))
    policy = ACTPolicy(
        replace(_config(samples), cameras=("wrist",)), samples.normalizer(), groups=("policy",)
    )
    with pytest.raises(ValueError, match="camera a frame came from"):
        fit(policy, samples, epochs=1, batch_size=4, device="cpu")
