"""Persistent device buffers for repeated Taxim renders of one shape."""

from __future__ import annotations

from typing import Any

import torch


class TaximWorkspace:
    """Own the large tensors whose shape is fixed by batch and image size."""

    def __init__(
        self, model: Any, batch: int, height: int, width: int,
        rows: int, cols: int,
    ) -> None:
        self.model = model
        self.shape = (batch, height, width)
        options = {"device": model.device, "dtype": torch.float32}
        image = (batch, 3, height, width)
        self.indent = torch.empty(self.shape, **options)
        self.height_map = torch.empty(self.shape, **options)
        self.deformed_gel = torch.empty(self.shape, **options)
        self.deformed_indent = torch.empty(self.shape, **options)
        self.sim_img = torch.empty(image, **options)
        self.dot_rgb = torch.empty(image, **options)
        self.grad_mag = torch.empty(self.shape, **options)
        self.grad_dir = torch.empty(self.shape, **options)
        self.u_mag = torch.empty(self.shape, **options)
        self.u_dir = torch.empty(self.shape, **options)
        self.slope_x = torch.empty(self.shape, **options)
        self.slope_y = torch.empty(self.shape, **options)
        self.min_dist2 = torch.empty(self.shape, **options)
        self.min_dist = torch.empty(self.shape, **options)
        self.dot_alpha = torch.empty(self.shape, **options)
        self.flow = torch.empty((batch, rows, cols, 2), **options)


def workspace_for(
    model: Any, batch: int, height: int, width: int,
    rows: int, cols: int,
) -> TaximWorkspace:
    """Return the cached workspace, allocating only for a new shape."""
    key = (batch, height, width, rows, cols)
    cache = getattr(model, "_scratch_cache", None)
    if cache is None:
        cache = {}
        model._scratch_cache = cache
    if key not in cache:
        cache[key] = TaximWorkspace(
            model, batch, height, width, rows, cols,
        )
    return cache[key]
