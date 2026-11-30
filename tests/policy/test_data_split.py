"""The by-episode split: which episodes a run holds out, and the halves' own indices.

A frame-level split leaks a trajectory into its own validation half, so the split is over whole episode markers and
the halves are checked to be disjoint and complete. Each half renumbers its own episode, step, length and start
indices, which is what the second half of these cases pins.
"""

from __future__ import annotations

import pytest
import torch

from _data_scene import _samples


# ---------------------------------------------------------------------------- the by-episode split


def test_split_holds_out_whole_episodes_and_partitions_the_dataset() -> None:
    """Holds out whole episodes, because a frame-level split leaks and the halves have to lose nothing."""
    samples = _samples((5, 4, 3, 6))
    train, validation = samples.split(validation_fraction=0.5, seed=11)
    trained = {int(marker) for marker in train.observation[:, 1].tolist()}
    validated = {int(marker) for marker in validation.observation[:, 1].tolist()}
    assert trained & validated == set()
    assert trained | validated == set(range(samples.num_episodes))
    assert train.num_frames + validation.num_frames == samples.num_frames
    assert train.num_episodes == validation.num_episodes == 2
    for half in (train, validation):
        assert sorted(set(half.episode.tolist())) == list(range(half.num_episodes))
        assert int(half.length.sum()) == half.num_frames
        assert int(half.start[0]) == 0, "a subset's own episode numbering starts at its own frame zero"
        for episode in range(half.num_episodes):
            start = int(half.start[episode])
            length = int(half.length[episode])
            assert int(half.step[start]) == 0
            assert int(half.episode[start + length - 1]) == episode
            assert int(half.step[start + length - 1]) == length - 1
            marked = half.observation[half.episode == episode][:, 1]
            assert len(set(marked.tolist())) == 1, "a subset's episode holds frames of exactly one source episode"
        for episode in range(half.num_episodes - 1):
            assert int(half.start[episode]) + int(half.length[episode]) == int(half.start[episode + 1])


def test_split_is_seeded_so_the_same_seed_gives_the_same_halves() -> None:
    """Seeds the split, which decides which episodes a run never trains on, so it must be reproducible."""
    samples = _samples((5, 4, 3, 6))
    first = samples.split(validation_fraction=0.5, seed=4)
    second = samples.split(validation_fraction=0.5, seed=4)
    different = samples.split(validation_fraction=0.5, seed=5)
    for left, right in zip(first, second):
        assert torch.equal(left.observation, right.observation)
        assert torch.equal(left.length, right.length)
    assert not torch.equal(first[1].observation, different[1].observation), "another seed holds out other episodes"


def test_split_of_a_zero_fraction_gives_an_empty_validation_half_that_still_has_shapes() -> None:
    """Returns an empty validation half for a fraction of zero, which is "measure nothing" and not a crash."""
    samples = _samples((5, 4, 3, 6))
    train, validation = samples.split(validation_fraction=0.0, seed=3)
    assert train.num_episodes == samples.num_episodes
    assert train.num_frames == samples.num_frames
    assert validation.num_frames == 0
    assert validation.num_episodes == 0
    assert validation.observation.shape == (0, samples.observation_dim)
    assert validation.action.shape == (0, samples.action_dim)
    for tensor in (validation.episode, validation.step, validation.length, validation.start):
        assert tensor.shape == (0,)
        assert tensor.dtype is torch.int64
    assert list(validation.chunks(4, 3, shuffle=False)) == []


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_split_refuses_a_positive_fraction_over_a_single_episode(fraction) -> None:
    """Refuses a positive fraction over one episode, which cannot be both halves."""
    with pytest.raises(ValueError) as error:
        _samples((7,)).split(validation_fraction=fraction, seed=0)
    assert "two episodes" in str(error.value)
    assert str(error.value).endswith("has 1"), "the message names how many episodes there are"


@pytest.mark.parametrize("fraction", [-0.1, 1.0, 1.5])
def test_split_refuses_a_fraction_outside_the_half_open_unit_interval(fraction) -> None:
    """Refuses a fraction outside [0, 1): one is an empty training half and a negative one is not a count."""
    with pytest.raises(ValueError) as error:
        _samples((5, 4, 3, 6)).split(validation_fraction=fraction, seed=0)
    assert "[0, 1)" in str(error.value)
