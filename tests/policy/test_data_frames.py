"""The camera frames: which episode, step and view a gathered batch's pictures are.

``(B, cameras, H, W, 3)`` is the same tensor whichever frames are in it, so these cases label every frame with its own
step, episode and view and read the provenance back off the returned tensor. That is also the pair-of-halves check a
validation loss is worth anything for: the two halves' frames must come from disjoint episodes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from export import ActionRepresentation, ActionSpace, Dataset, build_dataset

from policy.data import samples_from

from _data_scene import _dataset, _episode, _robot


# ------------------------------------------------------------------ the camera frames


_HEIGHT, _WIDTH = 4, 6
"""Frame size of the labelled fixtures: small enough to be free, big enough to have rows and columns to confuse."""


def _framed(lengths: tuple[int, ...] = (3, 2), views: tuple[str, ...] = ("wrist", "scene")) -> Dataset:
    """Builds a dataset whose every frame is *labelled*: red is its step, green its episode, blue its view.

    The same idea as the observation columns above — a gathered frame's provenance is readable off the returned tensor,
    so "the batch holds the frame of this step of this episode of this camera" is asserted on values rather than on a
    shape. The labels are also what makes a swapped camera axis, or a shifted step, visible at all.
    """
    episodes = []
    for index, length in enumerate(lengths):
        video = {}
        for offset, view in enumerate(views):
            frames = np.zeros((length, _HEIGHT, _WIDTH, 3), dtype=np.uint8)
            frames[..., 0] = np.arange(length)[:, None, None]
            frames[..., 1] = index
            frames[..., 2] = offset
            video[view] = frames
        episodes.append(replace(_episode(index, length, index), video=video))
    return build_dataset(episodes, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, chunk_size=3)


def _labels_of(batch, index: int = 0, camera: int = 0) -> tuple[int, int, int]:
    """Returns one frame's ``(step, episode, view offset)`` labels out of a batch's images."""
    frame = batch.images[index, camera]
    return int(frame[0, 0, 0]), int(frame[0, 0, 1]), int(frame[0, 0, 2])


def test_a_camera_selection_reads_the_frames_of_the_samples_it_returns() -> None:
    """The frames are gathered per sample and labelled: the batch's frame is that episode's, at that step, of that view.

    This is the one thing about the image path that a shape cannot check. ``(B, cameras, H, W, 3)`` is the same tensor
    whichever frames are in it, so a gather that read the wrong episode's video, or the step before the one the state
    belongs to, would train a model on pictures of a different moment without a single number looking wrong.
    """
    dataset = _framed((3, 2))
    samples = samples_from(dataset, cameras=("wrist",))
    assert samples.cameras == ("wrist",)
    assert samples.frames.shape == (_HEIGHT, _WIDTH)

    batch = samples.gather(torch.tensor([0, 2, 3]), chunk_size=2)
    assert tuple(batch.images.shape) == (3, 1, _HEIGHT, _WIDTH, 3)
    assert batch.images.dtype == torch.uint8, "the dataset's own bytes, not a float copy of them"
    # Frame 0 is episode 0 step 0, frame 2 is episode 0 step 2, frame 3 is episode 1 step 0: the fixture's lengths are
    # 3 and 2, so the row numbering is exactly that.
    assert [_labels_of(batch, row) for row in range(3)] == [(0, 0, 0), (2, 0, 0), (0, 1, 0)]

    # The camera axis is the caller's order, and it is a position: swapping two views is the same tensor shape.
    swapped = samples_from(dataset, cameras=("scene", "wrist"))
    assert swapped.cameras == ("scene", "wrist")
    batch = swapped.gather(torch.tensor([1]), chunk_size=1)
    assert tuple(batch.images.shape) == (1, 2, _HEIGHT, _WIDTH, 3)
    assert _labels_of(batch) == (1, 0, 1), "the first camera of the axis is the one named first"
    assert [int(batch.images[0, index, 0, 0, 2]) for index in range(2)] == [1, 0]


def test_the_frames_follow_the_episode_split() -> None:
    """A subset's frames are its own episodes', renumbered — the same indexing the observations get, one axis over.

    The labels carry the *original* episode, so this is also the pair-of-halves check the split exists for: the two
    halves' frames come from disjoint sets of episodes, which is what a validation loss is worth anything for.
    """
    samples = samples_from(_framed((3, 2, 2)), cameras=("wrist",))
    train, validation = samples.split(validation_fraction=0.34, seed=3)
    assert train.cameras == validation.cameras == ("wrist",)

    originals: list[set[int]] = []
    for half in (train, validation):
        labels: dict[int, int] = {}
        for row in range(half.num_frames):
            episode, step = int(half.episode[row]), int(half.step[row])
            step_label, episode_label, camera = _labels_of(half.gather(torch.tensor([row]), chunk_size=1))
            assert (step_label, camera) == (step, 0), "the frame is the step's own, of the camera named"
            labels.setdefault(episode, episode_label)
            assert labels[episode] == episode_label, "one episode of the subset is one episode of the dataset"
        assert len(labels) == half.num_episodes, "every episode of the subset was labelled by its own frames"
        originals.append(set(labels.values()))
    assert originals[0] and originals[1] and not (originals[0] & originals[1])


def test_a_state_only_training_set_carries_no_frames() -> None:
    """``cameras=()`` is the default and is a batch with no image tensor at all, not an empty one."""
    samples = samples_from(_framed((3, 2)))
    assert samples.cameras == () and samples.frames is None
    assert samples.gather(torch.tensor([0]), chunk_size=1).images is None
    assert samples.summary()["frames_of"] is None


def test_a_camera_that_cannot_be_read_is_refused_by_name() -> None:
    """Four ways a selection can have nothing to read, each refused where the samples are built.

    The first is the one a user meets: a number-only copy of a collection is a dataset without pictures, and the message
    has to say where the pictures are rather than hand a model zeros.
    """
    plain = _dataset((3, 2))
    with pytest.raises(ValueError, match="carries no camera frames"):
        samples_from(plain, cameras=("wrist",))

    dataset = _framed((3, 2))
    with pytest.raises(ValueError, match="do not include"):
        samples_from(dataset, cameras=("head",))

    # Two sizes: a model's image tensor stacks its cameras into one (cameras, 3, height, width).
    resized = replace(
        dataset,
        rows=tuple(
            replace(
                row,
                video={"wrist": row.video["wrist"], "scene": np.zeros((len(row.video["scene"]), _HEIGHT + 1, _WIDTH, 3), dtype=np.uint8)},
            )
            for row in dataset.rows
        ),
    )
    with pytest.raises(ValueError, match="different sizes"):
        samples_from(resized, cameras=("wrist", "scene"))

    # An episode that carries one view and not the other: a batch mixing them would be a batch with a hole in it.
    partial = replace(
        dataset,
        rows=(dataset.rows[0], replace(dataset.rows[1], video={"wrist": dataset.rows[1].video["wrist"]})),
    )
    with pytest.raises(ValueError, match="carries no frames for"):
        samples_from(partial, cameras=("wrist", "scene"))


def test_the_frames_a_training_set_reads_are_in_its_summary() -> None:
    """The run record says which cameras a model read and at what size, so a checkpoint's input is auditable."""
    samples = samples_from(_framed((3, 2)), cameras=("scene", "wrist"))
    assert samples.summary()["frames_of"] == {
        "cameras": ["scene", "wrist"],
        "height": _HEIGHT,
        "width": _WIDTH,
        "episodes": 2,
    }
