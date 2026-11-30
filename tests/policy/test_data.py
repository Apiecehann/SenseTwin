"""``policy.data``: the selected columns, the frame rows, the chunk gather and the by-episode split.

**Why this file exists.** Everything ``policy.data`` produces is an index: which state columns a name selects, which
frame a training row starts from, which frames a chunk reads, which episodes a split holds out. An off-by-one in any of
them yields tensors of exactly the right shape that train on the wrong numbers - a chunk that reaches one frame into
the next episode, a validation half that shares an episode with its training half - and no shape check downstream can
see either. So each number below is compared against something built here rather than against the implementation's own
idea of what is correct: a chunk's frame indices are recomputed from the fixture's own known episode lengths, a split's
disjointness is a set of episode markers, and a normaliser is checked against the subset it claims to describe.

**The hand-built fixtures carry their own identity in their columns.** :func:`_samples` writes the frame index, the
episode index and the step into the observation, and the action of frame ``r`` as ``10 * r + c``. A gathered chunk's
provenance is then readable straight off the returned tensors - an action value of 73 is frame 7, channel 3 - so "the
chunk never crosses an episode boundary" is asserted on values rather than on a shape, and a split's completeness is a
set of episode markers rather than a pair of counts.
"""

from __future__ import annotations

import numpy as np
import pytest

from policy.data import samples_from, select_columns

from _data_scene import _POLICY_COLUMNS, _dataset


# ---------------------------------------------------------------------------- selecting columns by name


def test_select_columns_returns_the_keys_columns_in_the_order_the_keys_are_given() -> None:
    """Pins the key order as the model's input order, so two keys must not come back in file order."""
    dataset = _dataset()
    indices, names = select_columns(dataset, ("policy.b", "policy.a"))
    assert indices == [4, 7], "policy.b is the first observation column at 4 and policy.a the last at 7"
    assert names == ("policy.b", "policy.a")
    assert [dataset.state_layout.channel_names[index] for index in indices] == list(names)


def test_select_columns_returns_a_group_in_file_order() -> None:
    """Takes every term of a group in the order the file holds them, which is not alphabetical order."""
    dataset = _dataset()
    indices, names = select_columns(dataset, ("policy",))
    assert indices == list(_POLICY_COLUMNS)
    assert names == ("policy.b", "policy.c.0", "policy.c.1", "policy.a")


def test_select_columns_refuses_a_key_that_matches_nothing_and_names_the_terms_it_has() -> None:
    """Refuses a key that selects nothing, because it is a typo in the study's independent variable."""
    dataset = _dataset()
    with pytest.raises(ValueError) as error:
        select_columns(dataset, ("policy.missing",))
    message = str(error.value)
    assert "policy.missing" in message
    assert "policy.b" in message and "policy.c" in message
    assert "arm.j0" in message, "the message lists the terms the dataset does have, robot channels included"


# ---------------------------------------------------------------------------- samples_from


def test_samples_from_builds_one_row_per_recorded_frame_in_episode_order() -> None:
    """Concatenates the episodes in file order, so a frame's row is its position in that concatenation."""
    dataset = _dataset((6, 5, 4))
    samples = samples_from(dataset, observation_keys=("policy",))
    assert samples.num_frames == 15
    assert samples.num_episodes == 3
    expected_observation = np.concatenate([row.state[:, list(_POLICY_COLUMNS)] for row in dataset.rows], axis=0)
    expected_action = np.concatenate([row.action for row in dataset.rows], axis=0)
    assert np.array_equal(samples.observation.numpy(), expected_observation.astype(np.float32))
    assert np.array_equal(samples.action.numpy(), expected_action.astype(np.float32))
    assert samples.observation_names == ("policy.b", "policy.c.0", "policy.c.1", "policy.a")
    assert samples.action_names == ("arm.j0", "arm.j1", "arm.grip")
    assert samples.chunk_size == dataset.chunk_size


def test_samples_from_records_start_step_and_length_consistently() -> None:
    """Keeps every derived index in agreement, or a chunk start is silently another episode's frame."""
    lengths = (6, 5, 4)
    samples = samples_from(_dataset(lengths), observation_keys=("policy",), chunk_size=2)
    assert samples.chunk_size == 2, "an explicit chunk length overrides the dataset's own"
    assert samples.length.tolist() == list(lengths)
    assert samples.start.tolist() == [0, 6, 11]
    for episode in range(samples.num_episodes):
        start = int(samples.start[episode])
        length = int(samples.length[episode])
        assert int(samples.episode[start]) == episode
        assert int(samples.step[start]) == 0
        assert int(samples.episode[start + length - 1]) == episode
        assert int(samples.step[start + length - 1]) == length - 1
        assert len(set(samples.step[start : start + length].tolist())) == length
    for episode in range(samples.num_episodes - 1):
        assert int(samples.start[episode]) + int(samples.length[episode]) == int(samples.start[episode + 1])
