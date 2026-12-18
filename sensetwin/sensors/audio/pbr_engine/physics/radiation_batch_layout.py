"""Packed ragged radiation batch layout description."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

META_COLUMNS = 17


@dataclass
class _Layout:
    task_meta: np.ndarray
    block_offsets: np.ndarray
    geometry_offsets: np.ndarray
    partial_offsets: np.ndarray
    output_offsets: np.ndarray
    float_bytes: int
    int_bytes: int
    output_count: int
    partial_count: int
    geometry_count: int
    block_count: int
    has_geometry: bool

    @property
    def working_bytes(self):
        values = self.float_bytes + self.int_bytes
        outputs = 16 * (self.output_count + self.partial_count)
        geometry = 8 * self.geometry_count if self.has_geometry else 0
        return values + outputs + geometry


def metadata_row(task, blocks, geometry, offsets):
    row = [task.nodes, task.samples, len(task.frequencies), task.rows,
           blocks, int(task.mode_kind == "frequency")]
    if task.distances is not None:
        return row + [*offsets[:4], -1, -1, -1, -1, 0, 0, offsets[4]]
    count = 0 if task.track is None else len(task.track)
    return row + [geometry, *offsets[4:7], *offsets[:3], offsets[3] // 7,
                  task.geometry_kind, count, offsets[7]]
