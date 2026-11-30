"""The chunk gather and the batching: which frames a chunk reads, and which frames a batch covers.

``Samples.gather`` turns chosen rows into their chunk of actions with the padding flag of the tail, and
``Samples.chunks`` splits every frame into batches, so both decide what a training step sees. The frame indices a
chunk is checked against are derived here from the fixture's own episode lengths rather than from the samples.
"""

from __future__ import annotations

import pytest
import torch

from _data_scene import _LENGTHS, _labels, _samples


def _chunk_frames(lengths: tuple[int, ...], row: int, chunk_size: int) -> list[int]:
    """Returns the frame each chunk position reads for *row*, derived from *lengths* and not from the samples."""
    episodes, steps, starts = _labels(lengths)
    episode = episodes[row]
    last = lengths[episode] - 1
    return [starts[episode] + min(steps[row] + offset, last) for offset in range(chunk_size)]


def _chunk_padding(lengths: tuple[int, ...], row: int, chunk_size: int) -> list[bool]:
    """Returns which chunk positions at *row* run past their episode's end, derived from *lengths*."""
    episodes, steps, _ = _labels(lengths)
    last = lengths[episodes[row]] - 1
    return [steps[row] + offset > last for offset in range(chunk_size)]


# ---------------------------------------------------------------------------- the chunk gather


@pytest.mark.parametrize(
    ("row", "chunk_size", "expected_action", "expected_padding"),
    [
        pytest.param(
            2,
            3,
            [[20.0, 21.0], [30.0, 31.0], [40.0, 41.0]],
            [False, False, False],
            id="chunk-ends-exactly-on-the-last-frame",
        ),
        pytest.param(
            1,
            6,
            [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0], [40.0, 41.0], [40.0, 41.0], [40.0, 41.0]],
            [False, False, False, False, True, True],
            id="chunk-longer-than-the-episode",
        ),
        pytest.param(
            6,
            3,
            [[60.0, 61.0], [70.0, 71.0], [80.0, 81.0]],
            [False, False, False],
            id="middle-of-episode-1",
        ),
        pytest.param(
            4,
            3,
            [[40.0, 41.0], [40.0, 41.0], [40.0, 41.0]],
            [False, True, True],
            id="last-frame-of-episode-0",
        ),
        pytest.param(
            3,
            3,
            [[30.0, 31.0], [40.0, 41.0], [40.0, 41.0]],
            [False, False, True],
            id="straddling-the-boundary",
        ),
    ],
)
def test_gather_returns_exactly_the_chunk_of_its_own_episode(
    row, chunk_size, expected_action, expected_padding
) -> None:
    """Reads the frame's action and the next ones of the same episode, repeating the last action in the tail.

    The values are written out rather than recomputed here, because a chunk that read the *next* episode's frames
    would have exactly the right shape and would only show up as a wrong number.
    """
    samples = _samples(_LENGTHS)
    batch = samples.gather(torch.tensor([row]), chunk_size)
    assert torch.equal(batch.action, torch.tensor([expected_action]))
    assert torch.equal(batch.is_pad, torch.tensor([expected_padding]))
    assert batch.is_pad.dtype is torch.bool
    assert torch.equal(batch.observation, samples.observation[torch.tensor([row])])
    assert batch.size == 1


@pytest.mark.parametrize("rows", [[0], [4, 9], [2, 7, 11], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
def test_gather_matches_a_chunk_computed_from_the_episode_lengths(rows) -> None:
    """Gathers a batch of chosen rows per row, and checks the whole batch against hand-derived indices."""
    lengths = _LENGTHS
    samples = _samples(lengths)
    chunk_size = 4
    batch = samples.gather(torch.tensor(rows), chunk_size)
    expected = torch.tensor([_chunk_frames(lengths, row, chunk_size) for row in rows], dtype=torch.int64)
    expected_padding = torch.tensor([_chunk_padding(lengths, row, chunk_size) for row in rows])
    assert torch.equal(batch.action, samples.action[expected])
    assert torch.equal(batch.is_pad, expected_padding)
    assert torch.equal(batch.observation, samples.observation[torch.tensor(rows)])
    assert batch.size == len(rows)


def test_no_gathered_chunk_reads_a_frame_of_another_episode() -> None:
    """Checks the failure the padding exists to prevent, on every frame of every episode.

    Each gathered action value decodes back to the frame it was read from, and that frame's episode is compared with
    the episode of the row the chunk belongs to.
    """
    lengths = _LENGTHS
    samples = _samples(lengths)
    episodes, _, starts = _labels(lengths)
    rows = torch.arange(samples.num_frames)
    batch = samples.gather(rows, chunk_size=4)
    frames = (batch.action[:, :, 0].to(torch.int64) // 10).tolist()
    for row, chunk in enumerate(frames):
        source = episodes[row]
        low, high = starts[source], starts[source] + lengths[source]
        for frame in chunk:
            assert episodes[frame] == source, f"row {row} of episode {source} read frame {frame}"
            assert low <= frame < high
    assert bool(batch.is_pad.any()), "an episode shorter than the chunk has to pad somewhere in this fixture"


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_gather_refuses_a_chunk_length_below_one(chunk_size) -> None:
    """Refuses a chunk length below one: a zero-length chunk is an empty target and a negative one counts backwards."""
    with pytest.raises(ValueError) as error:
        _samples().gather(torch.tensor([0]), chunk_size)
    assert "at least one action" in str(error.value)


# ---------------------------------------------------------------------------- batching


def test_chunks_with_a_seeded_generator_is_reproducible() -> None:
    """Seeds the permutation from the caller's generator, because a run repeats only if it comes from there."""
    samples = _samples(_LENGTHS)
    first = list(samples.chunks(4, 3, shuffle=True, generator=torch.Generator().manual_seed(7)))
    second = list(samples.chunks(4, 3, shuffle=True, generator=torch.Generator().manual_seed(7)))
    assert len(first) == len(second) == 3
    for left, right in zip(first, second):
        assert torch.equal(left.observation, right.observation)
        assert torch.equal(left.action, right.action)
        assert torch.equal(left.is_pad, right.is_pad)


def test_chunks_visits_every_frame_exactly_once() -> None:
    """Permutes the frames: a dropped or repeated frame would be a silently reweighted loss."""
    samples = _samples(_LENGTHS)
    batches = list(samples.chunks(4, 3, shuffle=True, generator=torch.Generator().manual_seed(7)))
    rows = torch.cat([batch.observation[:, 0].to(torch.int64) for batch in batches])
    assert rows.numel() == samples.num_frames
    assert sorted(rows.tolist()) == list(range(samples.num_frames))
    assert not torch.equal(rows, torch.arange(samples.num_frames)), "the seeded permutation is not the identity"


def test_a_batch_larger_than_the_dataset_yields_one_batch() -> None:
    """Covers the frames with one range, so a batch size past the end is one short batch and not an error."""
    samples = _samples(_LENGTHS)
    batches = list(samples.chunks(100, 3, shuffle=False))
    assert len(batches) == 1
    assert batches[0].size == samples.num_frames


def test_the_last_batch_may_be_shorter_and_the_batching_covers_the_rest() -> None:
    """Splits twelve frames into fives: the tail is dropped by nothing and padded by nothing."""
    samples = _samples(_LENGTHS)
    batches = list(samples.chunks(5, 3, shuffle=False))
    assert [batch.size for batch in batches] == [5, 5, 2]
    rows = torch.cat([batch.observation[:, 0].to(torch.int64) for batch in batches])
    assert torch.equal(rows, torch.arange(samples.num_frames))


@pytest.mark.parametrize(("batch_size", "chunk_size"), [(0, 3), (-1, 3), (4, 0), (4, -2)])
def test_chunks_refuses_a_batch_or_a_chunk_that_is_not_positive(batch_size, chunk_size) -> None:
    """Refuses both arguments when they are not positive: such a loop either never runs or never ends."""
    with pytest.raises(ValueError) as error:
        list(_samples().chunks(batch_size, chunk_size, shuffle=False))
    assert "positive" in str(error.value)
