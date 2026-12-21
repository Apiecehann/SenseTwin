"""Ordered source grouping and measured contact-run partitioning."""
from __future__ import annotations

import numpy as np


def source_groups(chunks):
    """Group chunks by source without renormalizing their contributions."""
    groups = {}
    for chunk in chunks:
        groups.setdefault(chunk.source_id, []).append(chunk)
    return groups


def contact_key(row):
    """Stable source/segment/canonical-pair/contact identity."""
    return (row.source_id, row.segment_id, row.member_a, row.member_b,
            row.port_a, row.port_b)


def contact_groups(rows):
    """Split a pair chunk into independently owned contact lifecycles."""
    groups = {}
    for row in rows:
        groups.setdefault(contact_key(row), []).append(row)
    return groups


def contact_runs(tracks, start_sample, sample_rate):
    """Yield constant measured and spectral runs in O(samples + boundaries)."""
    values = np.column_stack((tracks["N"], tracks["F"], tracks["v"],
                              tracks["P"], tracks["cutoff"]))
    changed = np.any(values[1:] != values[:-1], axis=1)
    boundaries = np.concatenate(([0], np.flatnonzero(changed) + 1,
                                 [len(values)]))
    for first, stop in zip(boundaries, boundaries[1:]):
        if stop > first:
            yield int(first), int(stop), start_sample + int(first)


def slice_tracks(tracks, first, stop):
    return {name: values[first:stop] for name, values in tracks.items()}
