"""Wood material axes are explicit and keep the legacy default."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.modal.block_axes import block_axes


def test_default_order_is_descending_physical_length():
    lengths, axes = block_axes((0.2, 0.4, 0.1))
    assert axes == (1, 0, 2)
    assert lengths == (0.4, 0.2, 0.1)


def test_explicit_grain_axis_keeps_physical_identity():
    lengths, axes = block_axes((0.2, 0.4, 0.1), grain_axis=0)
    assert axes == (0, 1, 2)
    assert lengths == (0.2, 0.4, 0.1)


@pytest.mark.parametrize("axis", [-1, 3, 1.5])
def test_invalid_grain_axis_is_rejected(axis):
    with pytest.raises(ValueError, match="grain_axis"):
        block_axes((0.2, 0.4, 0.1), grain_axis=axis)
