"""The software renderer's sheet: several views laid out into one picture.

The renderer itself — projection, culling, shading, painting and the camera's own lens — is `test_software.py`'s. What is
here is what happens to more than one of its frames: `side_by_side` puts two views of one instant in a row, `grid`
squares off more of them, and both draw the seam between panels and centre a panel of another resolution rather than
stretching it. So a layout is not a projection: it decides which camera a reader is looking at, and a grid that filled
its empty cell or stretched a short panel would say a camera saw something it did not.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_two_views_of_one_instant_are_laid_out_side_by_side():
    """Which view is which has to be a property of the picture, not of the order someone remembers.

    Two cameras on one instant is the whole point of the layout — the wide view says where the arm is and the close view
    says what the jaws are doing — so the first panel given has to be the leftmost one, and the seam has to be visible:
    without it the eye reads the join as scene geometry and the two views as one very wide picture.
    """
    from PIL import Image

    from visualization.software import BACKGROUND, side_by_side

    left = Image.new("RGB", (8, 4), (255, 0, 0))
    right = Image.new("RGB", (8, 4), (0, 255, 0))
    gap = 2

    composite = side_by_side([left, right], gap=gap)
    assert composite.size == (8 + gap + 8, 4), "the composite is not the two panels and their seam"
    pixels = np.asarray(composite)
    assert tuple(pixels[0, 0]) == (255, 0, 0), "the first panel did not land leftmost"
    assert tuple(pixels[0, 7]) == (255, 0, 0)
    assert tuple(pixels[0, 8]) == BACKGROUND, "the seam is not drawn"
    assert tuple(pixels[0, 9]) == BACKGROUND
    assert tuple(pixels[0, 10]) == (0, 255, 0), "the second panel did not land rightmost"

    # A panel of another size is centred, not stretched: a shorter sensor is a different resolution, not a different
    # aspect ratio, and stretching it would move every pixel off its projection.
    shorter = Image.new("RGB", (8, 2), (0, 0, 255))
    taller = side_by_side([shorter, right], gap=0)
    assert taller.size == (16, 4)
    assert tuple(np.asarray(taller)[0, 0]) == BACKGROUND, "the shorter panel was stretched to the full height"
    assert tuple(np.asarray(taller)[1, 0]) == (0, 0, 255)

    with pytest.raises(ValueError):
        side_by_side([])
    with pytest.raises(ValueError):
        side_by_side([left], gap=-1)


def test_more_views_than_a_row_are_laid_out_in_a_grid():
    """One row is unreadable past two or three views, so the rest are squared off — with the same seam and centring."""
    from PIL import Image

    from visualization.software import BACKGROUND, grid

    panels = [Image.new("RGB", (4, 3), (index, 0, 0)) for index in range(5)]
    composite = grid(panels, gap=1)
    # ceil(sqrt(5)) = 3 across, so five panels are two rows: three and then two.
    assert composite.size == (3 * 4 + 2 * 1, 2 * 3 + 1 * 1)
    pixels = np.asarray(composite)
    assert tuple(pixels[0, 0]) == (0, 0, 0), "the first panel is not in the top-left cell"
    assert tuple(pixels[0, 4]) == BACKGROUND, "the seam between the first two columns is not drawn"
    assert tuple(pixels[0, 5]) == (1, 0, 0)
    assert tuple(pixels[4, 0]) == (3, 0, 0), "the second row does not start with the fourth panel"
    # The sixth cell is empty and stays the background rather than repeating a neighbour: a grid that fills it is a grid
    # that lies about which camera saw what.
    assert tuple(pixels[3 + 1, 8 + 2]) == BACKGROUND

    # Columns are the caller's when it has a reason, and a shorter panel is centred in its cell rather than stretched.
    shorter = Image.new("RGB", (4, 1), (9, 0, 0))
    two = grid([panels[0], shorter], columns=2, gap=0)
    assert two.size == (8, 3)
    stacked = np.asarray(two)
    assert tuple(stacked[0, 0]) == (0, 0, 0), "the full-height panel does not fill its cell"
    assert tuple(stacked[0, 4]) == BACKGROUND, "the shorter panel was stretched to the cell's height"
    assert tuple(stacked[1, 4]) == (9, 0, 0), "the shorter panel is not centred in its cell"

    with pytest.raises(ValueError):
        grid([])
    with pytest.raises(ValueError):
        grid([panels[0]], gap=-1)
    with pytest.raises(ValueError):
        grid([panels[0]], columns=0)


def test_two_views_of_one_size_come_out_of_either_layout_the_same():
    """`grid` is `side_by_side` squared off, so the two-view case of one is the two-view case of the other."""
    from PIL import Image

    from visualization.software import grid, side_by_side

    left = Image.new("RGB", (8, 4), (255, 0, 0))
    right = Image.new("RGB", (8, 4), (0, 255, 0))
    assert np.array_equal(np.asarray(grid([left, right])), np.asarray(side_by_side([left, right])))
