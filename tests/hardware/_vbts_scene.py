"""The press two of the vbts files build: the pad's rest state with a stated region of its coat raised.

`tests/hardware/test_vbts.py` and its siblings each build their own scene, and `_press` is the one thing two of them
state the same way — a deformation whose answer is known in closed form, so a case is about the ray cast or the
picture rather than about a solver. The fixtures all of them share live in `tests/hardware/conftest.py`.
"""

from __future__ import annotations

import numpy as np

from hardware.sensors.vbts import PadState


def _press(rig, depth: float, *, x: tuple[float, float] | None = None, y: tuple[float, float] | None = None) -> PadState:
    """Returns the pad's rest state with its coat raised a distance [m] over a region of the contact face.

    The region is stated in the pad's own metres, which is what an asset's vertices have: a coat vertex is the thing that
    moves, and a pixel is what the grid under it then reads.
    """
    state = PadState.at_rest(rig)
    vertices = np.asarray(state.vertices, dtype=np.float64).copy()
    local = rig.mesh.vertices
    mask = rig.fabrication.coat.copy()
    if x is not None:
        mask &= (local[:, 0] >= x[0]) & (local[:, 0] <= x[1])
    if y is not None:
        mask &= (local[:, 1] >= y[0]) & (local[:, 1] <= y[1])
    assert mask.any(), "a press with no vertex in it would deform nothing"
    vertices[mask, 2] += depth
    return PadState(pad_frame=state.pad_frame, vertices=vertices.astype(np.float32))
