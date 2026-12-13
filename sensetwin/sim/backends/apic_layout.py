"""Explicit capture-side layouts for loaded Warp 1.17 APIC parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import warp as wp


@dataclass(frozen=True)
class TensorLayout:
    """Capture-side layout required to bind a loaded APIC parameter.

    ``shape`` and ``strides`` describe the Warp-adapter view; strides are in
    bytes. ``storage_offset_bytes`` is relative to the Torch storage base, and
    ``storage_nbytes`` covers the whole allocation shared by APIC regions.
    """

    dtype: Any
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    storage_offset_bytes: int
    storage_nbytes: int


def validate_names(
    graph_params: dict[str, Any],
    templates: dict[str, torch.Tensor],
    layouts: dict[str, TensorLayout],
) -> None:
    """Require templates and layouts to cover exactly the graph parameters."""
    expected = set(graph_params)
    if set(templates) != expected:
        raise ValueError(
            "Templates must match graph parameters exactly; "
            f"missing={sorted(expected - set(templates))}, "
            f"extra={sorted(set(templates) - expected)}"
        )
    if set(layouts) != expected:
        raise ValueError(
            "Layouts must match graph parameters exactly; "
            f"missing={sorted(expected - set(layouts))}, "
            f"extra={sorted(set(layouts) - expected)}"
        )


def validate_layout(
    name: str, wrapped: wp.array, layout: TensorLayout
) -> None:
    """Reject a template unless every declared layout field matches exactly."""
    actual = {
        "dtype": wrapped.dtype,
        "shape": tuple(wrapped.shape),
        "strides": tuple(wrapped.strides),
        "storage_offset_bytes": wrapped.ptr - wrapped._storage_base_ptr,
        "storage_nbytes": wrapped._storage_nbytes,
    }
    expected = {
        "dtype": layout.dtype,
        "shape": tuple(layout.shape),
        "strides": tuple(layout.strides),
        "storage_offset_bytes": layout.storage_offset_bytes,
        "storage_nbytes": layout.storage_nbytes,
    }
    for field, value in expected.items():
        if actual[field] != value:
            raise ValueError(
                f"Parameter {name!r} {field} differs from layout: "
                f"expected {value!r}, got {actual[field]!r}"
            )
