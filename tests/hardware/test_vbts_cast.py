"""The ray cast under the coat: the depth plane a pressed pad casts, and the two normals that are read off it.

`hardware/sensors/vbts_cast.py` is the subject, and `tests/hardware/test_vbts.py` is the file this was split out of:
the plane, the pixel convention that says which axis a press shows up in, `depth_to_normal`'s slope and the coat's own
`vertex_normals` are one subject — what a ray finds — against the picture the network draws from it. The `rig` and the
device release come from `tests/hardware/conftest.py`, and a press is built by `_press` in `_vbts_scene`.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hardware.sensors.pad import PadGrid
from hardware.sensors.vbts import (
    RAY_MAX_DISTANCE,
    PadState,
    VbtsRenderer,
    depth_to_normal,
    vertex_normals,
)

from _vbts_scene import _press

pytestmark = pytest.mark.slow
"""Every case here casts rays on a GPU, which is what the tier's renderer is; `tools/diag_tactile.py` is its tool."""


@pytest.fixture(scope="module")
def renderer(rig):
    """A depth-only renderer at the shipped grid: the ray cast without a network, which is the part that must be right."""
    made = VbtsRenderer(rig, device="cuda:0")
    try:
        yield made
    finally:
        del made


def test_the_rest_state_casts_a_flat_zero_depth(renderer) -> None:
    """At rest the coat is the ray grid's own plane, so every ray travels its full start level and reports nothing."""
    depth = renderer.depth(PadState.at_rest(renderer.rig))
    assert depth.shape == (400, 400)
    assert depth.max() < 1e-6, "float32 rounding, and nothing else"
    assert np.isfinite(depth).all()


def test_a_coat_raised_off_its_plane_casts_its_own_indentation(renderer, rig) -> None:
    """Raise every coat vertex by 1 mm and every pixel reads 1 mm — the closed-form answer, not a previous picture.

    Every ray that hit the coat now travels exactly one millimetre less, and the grid's footprint is inside the coat's
    own outline (the grid spans +/-15.83 mm and the coat's outermost vertices are at +/-20 mm), so this is a statement
    about the whole frame rather than about a patch of it.
    """
    depth = renderer.depth(_press(rig, 1.0e-3))
    assert depth.min() == pytest.approx(1.0e-3, abs=2e-6)
    assert depth.max() == pytest.approx(1.0e-3, abs=2e-6)


def test_a_gel_carried_behind_its_own_frame_casts_no_indentation(renderer, rig) -> None:
    """A pad the frame has left behind is not a pressed pad, and the plane has to say so.

    The carry is one rigid increment per **sub-step**, applied before that step's sub-steps and read after them, so the
    whole gel stands one sub-step of the frame's own travel behind the frame its rays are stated in — every vertex moved
    and none of them deformed. Measured on the shipped pair in free space the transport spans **-0.0694 .. +0.0087 mm**
    on one jaw, whose normal points along the travel, and **-0.0687 .. 0.0000 mm** on the other, whose normal points the
    other way (`tests/integration/test_tactile_pad.py`); a plane is an *indentation*, so the negative half is clipped
    away and the pair read **0.0983 mm and 0.0000 mm** with nothing touching either of them before the subtraction
    existed. Both are the arm, which is what `pad_flow` removes from the markers and what this removes here.
    """
    state = PadState.at_rest(rig)
    for shift in (1.0e-3, -1.0e-3):
        vertices = np.asarray(state.vertices, dtype=np.float64) + np.array([0.0, 0.0, shift])
        plane = renderer.depth(PadState(pad_frame=state.pad_frame, vertices=vertices.astype(np.float32)))
        assert plane.max() < 1e-6, (
            f"a rigid {shift * 1e3:+.1f} mm transport of the whole gel reads {float(plane.max()) * 1e3:.4f} mm as an "
            f"indentation, and the gel is not deformed at all"
        )


def test_a_press_deeper_than_the_clip_is_reported_at_the_clip(renderer, rig) -> None:
    """The depth plane is bounded by the grid's own clip, which is what keeps a squeezed pad inside its calibration."""
    depth = renderer.depth(_press(rig, renderer.grid.depth_clip * 2.0))
    assert depth.max() == pytest.approx(renderer.grid.depth_clip, rel=1e-5)
    assert depth.min() == pytest.approx(renderer.grid.depth_clip, rel=1e-5)


def test_raising_the_coats_positive_x_half_shows_up_in_the_high_columns(renderer, rig) -> None:
    """The transpose pin, one axis at a time: a press on the pad's ``+x`` tilts the frame's **columns**.

    Taccel puts the row index on ``x`` — in its ray grid and in its positional encoding alike — so a port that inherited
    its convention would tilt this press down the rows instead. The pad is square, which is why nothing in Taccel's own
    results distinguishes the two; what distinguishes them here is an assertion. The press is a *half* of the coat, so
    the profile is a gradient across it rather than a step — what the test asks is which axis varies and which one does
    not.
    """
    depth = renderer.depth(_press(rig, 1.0e-3, x=(0.0, 0.02)))
    columns = depth.mean(axis=0)
    rows = depth.mean(axis=1)
    assert columns[-40:].mean() > columns[:40].mean() + 0.4e-3, "the +x side is at the end of the column axis"
    assert rows[:40].mean() == pytest.approx(rows[-40:].mean(), abs=1e-4), (
        "an x press is symmetric down the row axis, so a row profile that tilts is the transpose this pins"
    )


def test_raising_the_coats_negative_y_half_shows_up_in_the_low_rows(renderer, rig) -> None:
    """The other axis, and the other way: a press on the pad's ``-y`` tilts the frame's **rows**."""
    depth = renderer.depth(_press(rig, 1.0e-3, y=(-0.02, 0.0)))
    columns = depth.mean(axis=0)
    rows = depth.mean(axis=1)
    assert rows[:40].mean() > rows[-40:].mean() + 0.4e-3, "the -y side is at the start of the row axis"
    assert columns[:40].mean() == pytest.approx(columns[-40:].mean(), abs=2e-4)


def test_an_unhit_ray_reads_as_a_pad_at_rest(rig) -> None:
    """The miss sentinel is a stated number, not whatever the buffer held: a ray that hits nothing is no indentation.

    A grid wide enough that all of its rays pass beside the coat is the case Taccel's own kernel does **not** handle: it
    writes a depth only on a hit, so a miss keeps the previous frame's value and the hole in a picture becomes a stale
    plate.
    """
    from dataclasses import replace

    grid = PadGrid(width=4, height=4, pixel_size=0.1, ray_start_level=0.01)
    assert grid.extent[0] / 2 > 0.02, "the grid must reach past the coat's own outline for this to be a miss"
    wide = VbtsRenderer(replace(rig, grid=grid), device="cuda:0")
    depth = wide.depth(PadState.at_rest(rig))
    assert depth.shape == (4, 4)
    assert depth.max() == 0.0, "a ray that hits nothing is clipped to no indentation"
    assert RAY_MAX_DISTANCE > grid.ray_start_level + grid.depth_clip


def test_depth_to_normal_is_the_surfaces_own_slope_whatever_the_grid_is() -> None:
    """A flat plane's normal is ``+z``, and a ramp's is its slope in metres per metre — at every pixel size.

    The one degree of freedom this function has is the unit its difference quotient is taken in, and it is the whole
    difference between a picture that moves with a press and one that does not. Stated as arithmetic: the *same* physical
    ramp sampled at three pixel sizes is the same surface, so it has to come back as the same normal.
    """
    flat = torch.zeros(4, 4)
    assert torch.allclose(depth_to_normal(flat, 0.5e-3), torch.tensor([0.0, 0.0, 1.0]).expand(4, 4, 3))

    # A slope of 0.5 m/m: half a millimetre of rise for every millimetre across, whatever a pixel is worth.
    expected = torch.tensor([-0.5, 0.0, 1.0], dtype=torch.float64) / np.sqrt(1.25)
    for pixel_size in (79.375e-6, 0.5e-3, 2.5e-3):
        ramp = torch.tensor([[0.0, 1.0, 2.0, 3.0]] * 4, dtype=torch.float64) * 0.5 * pixel_size
        normal = depth_to_normal(ramp, pixel_size)
        assert torch.allclose(normal[1:-1, 1:-1], expected.expand(2, 2, 3), atol=1e-9), (
            f"a slope of 0.5 m/m at {pixel_size} m/px is the same surface as at any other pixel size"
        )
        assert torch.allclose(
            torch.linalg.vector_norm(normal, dim=-1), torch.ones(4, 4, dtype=torch.float64), atol=1e-9
        )

    # And the unit is the pixel: one metre of rise per pixel *is* a slope of one.
    assert torch.allclose(
        depth_to_normal(torch.tensor([[0.0, 1.0, 2.0, 3.0]] * 4), 1.0)[1:-1, 1:-1],
        torch.tensor([-1.0, 0.0, 1.0]).div(np.sqrt(2.0)).expand(2, 2, 3),
        atol=1e-6,
    )


def test_a_vertex_normal_is_the_coats_own_and_not_the_files_winding(rig) -> None:
    """The normal a coarse coat has at its vertices, and why the file's own winding cannot be summed directly.

    ``hardware.sensors.pad.boundary_faces`` states every face in the winding of the *tet that owns it*, and neighbouring
    tets do not agree: on the shipped coat's 59 faces **28** wind one way and **31** the other. A flat coat is the case
    where that shows in the answer rather than in a picture — every face normal is ``+z`` or ``-z``, so a straight sum
    cancels, reaching **3.6e-12 m^2** at the worst vertex where a single face normal is **9.3e-6**. Normalising that
    divides by nothing, which is why every face is flipped to the side the camera is on first.
    """
    used, triangles = rig.coat_topology()
    points = np.asarray(rig.rest_vertices(), dtype=np.float64)[used]
    normals = vertex_normals(points, triangles)

    assert normals.shape == (used.size, 3)
    assert np.linalg.norm(normals.astype(np.float64), axis=1) == pytest.approx(np.ones(used.size), abs=1e-6)
    assert (normals[:, 2] > 0.0).all(), "the coat is the face the camera is on, so its normal is the +z one"
    assert normals == pytest.approx(np.tile([0.0, 0.0, 1.0], (used.size, 1)), abs=1e-6), "a flat coat has no tilt"

    corners = points[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert int((faces[:, 2] > 0.0).sum()) == 28, "the tets disagree about which way round a boundary face is"
    naive = np.zeros_like(points)
    for corner in range(3):
        np.add.at(naive, triangles[:, corner], faces)
    assert float(np.linalg.norm(naive, axis=1).min()) < 1e-9, (
        "the file's own winding cancels on a flat coat, which is why every face is flipped to the side the camera is on"
    )


def test_a_state_that_is_not_a_body_is_refused(rig) -> None:
    """A pose is a transform and a body is ``(n, 3)``; a state that is neither is refused where it is built."""
    with pytest.raises(ValueError):
        PadState(pad_frame=np.eye(3), vertices=np.zeros((4, 3)))
    with pytest.raises(ValueError):
        PadState(pad_frame=np.eye(4), vertices=np.zeros((4, 4)))
    frame = np.eye(4)
    frame[:3, 3] = [0.1, 0.2, 0.3]
    state = PadState.at_rest(rig, frame)
    assert state.vertices[0].tolist() == pytest.approx(
        (rig.mesh.vertices[0] + np.array([0.1, 0.2, 0.3])).tolist(), abs=1e-6
    )
