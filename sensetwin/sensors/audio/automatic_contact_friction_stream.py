"""Automatic-contact window grouping over shared friction contracts."""
from __future__ import annotations

from .automatic_contact_friction_metrics import activity_metrics
from .pbr_engine.core.friction_stream import (
    FrictionChunk, MemberFrictionRow, PairFrictionEvidence, aggregate_pair,
    canonical_members, row_from_contact,
)

__all__ = [
    "FrictionChunk", "MemberFrictionRow", "PairFrictionEvidence",
    "activity_metrics", "aggregate_pair", "canonical_members",
    "chunk_from_window", "iter_chunks", "row_from_contact",
]


def _window_rows(window):
    batches = getattr(window, "batches", ())
    rows = getattr(window, "rows", None)
    if rows is not None:
        return tuple(rows)
    return tuple(row for batch in batches for row in _batch_rows(batch))


def _batch_rows(batch):
    values = getattr(batch, "friction_rows", batch)
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return ()
    return tuple(values)


def iter_chunks(windows, rows=None, sr=48000):
    """Split window rows into stable per-pair chunks in O(window rows)."""
    for window in windows:
        values = _current_rows(window, rows, sr)
        for pair, group in _chunk_groups(values):
            yield chunk_from_window(window, group)


def _chunk_groups(values):
    groups = {}
    for row in values:
        normalized = row_from_contact(row)
        key = (normalized.pair, normalized.source_id, normalized.segment_id)
        groups.setdefault(key, []).append(row)
    return sorted(groups.items())


def chunk_from_window(window, rows) -> FrictionChunk:
    """Build one stable pair chunk from one canonical window group."""
    normalized = tuple(row_from_contact(row) for row in rows)
    pairs = {row.pair for row in normalized}
    if len(pairs) != 1:
        raise ValueError("Friction window must identify exactly one pair")
    pair = next(iter(pairs))
    first = min(normalized, key=lambda row: (
        row.source_id, row.segment_id, row.start_s))
    return FrictionChunk(
        first.source_id, first.segment_id, int(window.chunk_index),
        pair[0], pair[1], int(window.start_sample), int(window.stop_sample),
        tuple(rows))


def _current_rows(window, rows, sr):
    if rows is None:
        return _window_rows(window)
    return _provided_rows(window, rows, sr)


def _provided_rows(window, rows, sr):
    values = rows(window) if callable(rows) else rows
    if isinstance(values, dict):
        return tuple(values.get(int(window.chunk_index), ()))
    start = int(window.start_sample) / float(sr)
    stop = int(window.stop_sample) / float(sr)
    return tuple(row for row in values if _row_overlaps(row, start, stop))


def _row_overlaps(row, start, stop):
    row_start = float(_value(row, "start_s", 0.0))
    row_end = float(_value(row, "end_s", row_start))
    return row_end > start and row_start < stop


def _value(row, name, default):
    value = getattr(row, name, default)
    return default if value is None else value
