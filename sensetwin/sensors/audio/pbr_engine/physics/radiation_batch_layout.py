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
