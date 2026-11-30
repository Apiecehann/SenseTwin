"""What ``tools/diag_tactile.py`` reports about a press's own contact boundary, and about the two casts it prints.

The press that tool makes is a flat square indenter on a pinned pad, so its own edge is the only boundary in the plane
and the plane's step there is the sharpest edge this sensor can be shown. These cases pin the two readings that line
carries, on planes whose answer is known: which columns it calls the indenter's own boundary, and that a plane which
*is* the object gives the line's two shares as one number.

And they pin which of the two casts each of the tool's two planes is *of*: the tool reports the plane asked for and the
other surface beside it whichever was asked for, so both casts are built whichever was asked for — a sight built only
for ``shapes`` is what made the default ``coat`` run print the coat's own plane twice under the shapes' name.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import warp as wp

import newton

from hardware.sensors.pad import PadGrid, read_pad
from hardware.sensors.tactile_constants import PAD_CAST_COAT, PAD_CAST_SHAPES, PAD_CASTS
from tools.diag_tactile import INDENTER_HALF, _boundary_report, _renderers

STEPS = re.compile(r"steps ([0-9.]+) mm against the ([0-9.]+) mm")
SHARES = re.compile(r"\(([0-9.]+)%\) for an object that is ([0-9.]+)%")
BOUNDARY = re.compile(r"falls between columns ([0-9]+) and ([0-9]+) of ([0-9]+)")

PAD = "franka_pad_lattice"
"""The pad the tool's own press is made with [-], whose rig both of its renderers are built from.

Its **asset** is all a renderer needs: a coat cast reads the rig, and a cast at the shapes reads the model, which the
case below builds out of a single box rather than solving the tool's press.
"""


def _inside_column(grid: PadGrid) -> int:
    """The last column inside the indenter's own footprint, computed the way the tool computes it."""
    return int(np.floor((grid.width - 1) / 2.0 + INDENTER_HALF / grid.pixel_size))


def _plane(grid: PadGrid, plateau: float, sharp: slice | None = None) -> np.ndarray:
    """Returns a plane that is ``plateau`` over the indenter's own square footprint and at rest outside it [m].

    ``sharp`` writes a step twice as deep somewhere else, which is what a plane whose steepest place is *not* the
    object's own boundary looks like.
    """
    plane = np.zeros((grid.height, grid.width), dtype=np.float64)
    column = _inside_column(grid)
    inside = np.s_[grid.width - 1 - column : column + 1]
    plane[inside, inside] = plateau
    if sharp is not None:
        plane[sharp] = 2.0 * plateau
    return plane


def test_the_report_names_the_indenter_s_own_boundary_columns():
    """The boundary is the indenter's half-width as the grid resolves it, and not the middle of the plane."""
    grid = PadGrid()
    column = _inside_column(grid)
    line = _boundary_report(_plane(grid, 4e-4), grid, INDENTER_HALF)
    inside, outside, width = (int(value) for value in BOUNDARY.search(line).groups())
    assert (inside, outside, width) == (column, column + 1, grid.width)
    assert "16.0 mm indenter" in line


def test_a_plane_that_is_the_object_gives_the_two_shares_as_one_number():
    """A plateau exactly the indenter's own footprint is the object drawn in the plane, and the two shares agree.

    That is what makes the pair readable: the share of pixels above half the press is the *extent* the plane carries, and
    the indenter's own share is what it would be if the plane were the object. Measured on a real press the two come out
    **20.74 %** (**33180** of **160000** pixels) against **25.52 %**, and the step at the object's own boundary,
    **0.0024 mm**, is no larger than the **0.0024 mm** the plane steps anywhere — the other half of the same statement,
    and 4.8x the **0.0005 mm** Taccel's own coarser mesh produces for the same press.
    """
    grid = PadGrid()
    line = _boundary_report(_plane(grid, 4e-4), grid, INDENTER_HALF)
    pressed, footprint = (float(value) for value in SHARES.search(line).groups())
    assert pressed == pytest.approx(footprint, abs=0.1), line
    assert footprint == pytest.approx(100.0 * (2.0 * INDENTER_HALF) ** 2 / grid.extent[0] ** 2, abs=0.01)
    across, anywhere = (float(value) for value in STEPS.search(line).groups())
    assert across == pytest.approx(anywhere, rel=1e-6), line


def test_an_edge_that_is_not_the_steepest_place_in_the_plane_reads_as_such():
    """The contrast the line prints is what says a boundary is *not* a silhouette, so a plane with a sharper feature
    elsewhere must show the indenter's own step below the plane's largest one."""
    grid = PadGrid()
    sharp = np.s_[:, int(0.8 * grid.width) :]
    line = _boundary_report(_plane(grid, 4e-4, sharp=sharp), grid, INDENTER_HALF)
    across, anywhere = (float(value) for value in STEPS.search(line).groups())
    assert across == pytest.approx(0.4, rel=0.1), line
    assert anywhere == pytest.approx(0.8, rel=0.1), line


@pytest.mark.slow
@pytest.mark.parametrize("asked", PAD_CASTS)
def test_the_plane_reported_as_the_other_cast_is_the_other_cast(asked: str) -> None:
    """**The bug this case is for.** The tool prints both planes whichever one was asked for, so it has to build both.

    A sight was built only when ``--cast-at shapes`` was asked for, and the renderer standing for the *other* cast was
    then handed no sight either way — so the default ``coat`` run printed the coat's plane twice, once under the
    shapes' name: two identical maxima and a difference of **0.0000 mm** on average, which is exactly the difference
    that line exists to report. A scene of one box is enough to tell the two casts apart, and it is the *renderer's own*
    ``sight`` that says which surface its plane is of rather than the numbers in it.
    """
    rig = read_pad(PAD)
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(body=body, hx=0.006, hy=0.006, hz=0.001)
    builder.color()
    model = builder.finalize()
    state = model.state()
    renderer, beside, other = _renderers(rig, model, lambda: state, cast_at=asked, device="cuda:0")
    assert other == (PAD_CAST_SHAPES if asked == PAD_CAST_COAT else PAD_CAST_COAT), (
        f"a {asked} cast is reported beside the other of the two, and not beside itself"
    )
    assert (renderer.sight is None) == (asked == PAD_CAST_COAT), f"the plane asked for is a {asked} plane"
    assert (beside.sight is None) == (other == PAD_CAST_COAT), (
        f"the plane reported as the {other} cast is a {asked} cast, which prints one plane under two names"
    )
