"""Chunk ordering and refusal semantics (docs/11-recording §6)."""

import numpy as np
import pytest

from recording.reader_align import _merge_many
from recording.reader_sdk import _Rows
from recording.schema import RecordingError


def rows(steps, *, width=3, kind="scalars", size=None):
    steps = np.asarray(steps, dtype=np.int64)
    values = np.repeat(steps[:, None] * 10, width, axis=1).astype(np.float64)
    payloads = () if kind == "scalars" else tuple(str(step).encode() for step in steps)
    return _Rows("sample", steps, values, payloads, size, kind)


@pytest.mark.parametrize("kind,width", [("scalars", 3), ("image", 0), ("depth", 4)])
def test_out_of_order_chunks_keep_numbers_and_payloads_on_the_same_step(kind, width):
    result = _merge_many(
        [
            rows([4, 1], width=width, kind=kind, size=(2, 2)),
            rows([3], width=width, kind=kind),
            rows([0, 2], width=width, kind=kind),
        ]
    )
    np.testing.assert_array_equal(result.steps, np.arange(5))
    np.testing.assert_array_equal(
        result.values, np.repeat((np.arange(5) * 10)[:, None], width, axis=1)
    )
    assert result.payloads == (
        () if kind == "scalars" else (b"0", b"1", b"2", b"3", b"4")
    )
    assert result.size == (2, 2)
    assert result.kind == kind


def test_ordered_chunks_and_empty_chunks_keep_their_values():
    result = _merge_many([rows([]), rows([0, 1]), rows([]), rows([2, 3])])
    np.testing.assert_array_equal(result.steps, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.values[:, 0], [0, 10, 20, 30])


@pytest.mark.parametrize(
    "chunks",
    [
        ([0, 2], [1], [2, 3]),
        ([2, 0, 2],),
        ([0, 1], [1, 2]),
    ],
)
def test_duplicate_steps_are_refused_even_when_not_adjacent(chunks):
    with pytest.raises(RecordingError, match="sample holds more than one row at step"):
        _merge_many([rows(steps) for steps in chunks])


def test_changed_channel_width_is_refused():
    with pytest.raises(RecordingError, match="one channel is one width"):
        _merge_many([rows([0]), rows([1], width=4)])
