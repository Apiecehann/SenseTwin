"""The shape selection all three contact switches share, against the stub builder.

The three cases here are ``deps.newton_contact_shapes``': the match is on the **body** label and case-insensitively,
and a token that matched nothing is refused rather than silently selecting a subset of the grasp. Moved verbatim
out of ``tests/deps/test_newton_contact.py``.
"""

from __future__ import annotations

import pytest

from deps.newton_contact import (
    _select_shapes,
)

from _newton_contact_scene import _scene


# --------------------------------------------------------------------------- selection


def test_the_selection_takes_the_collider_and_not_the_visual_mesh():
    """The finger body owns both; only the collider belongs to the grasp.

    This is the reason the selection matches the **body** label and then requires ``COLLIDE_SHAPES``: the visual mesh
    shares the finger's body label, so a body-only match would flag geometry that never collides and — worse — would
    look like a successful selection.
    """
    builder = _scene()
    found = _select_shapes(builder, ("panda_leftfinger",))
    assert found == {"panda_leftfinger": [2]}, "shape 3 is the `visuals/` mesh and carries no COLLIDE_SHAPES"


def test_the_selection_is_case_insensitive():
    """The task names its object ``cup_yellow``; the prim the importer produces is ``Cup_yellow``.

    An exact-case match selects nothing, and an earlier probe in this project reported "the pads never touched the
    object" on a run with 800 N of jaw force for exactly that reason.
    """
    builder = _scene()
    assert _select_shapes(builder, ("cup_yellow",)) == {"cup_yellow": [1]}
    assert _select_shapes(builder, ("CUP_YELLOW",)) == {"CUP_YELLOW": [1]}


def test_a_token_that_matches_nothing_is_an_error_not_an_empty_selection():
    """A partial selection is the expensive failure, so it is not allowed to be a quiet one."""
    builder = _scene()
    with pytest.raises(RuntimeError, match="no colliding shape"):
        _select_shapes(builder, ("cup_yellow", "panda_rightfinger"))
