"""What more than one appearance file opens with: the hand-written shape rows and the refusal helper.

`tests/tasks/test_appearance.py` and the files beside it judge the rig, the paint, the map and the sky separately, so
the two-environment rows every colour and map case draws against, and the refusal helper all of them call, live here
rather than being restated in each --- a test module does not import another."""

from __future__ import annotations

import pytest

from hardware.sensors.appearance import ShapeRow
from tasks.appearance import AppearanceCfg


AUTHORED = (0.6262, 0.4614, 0.2934)
"""The cup's own row: the sRGB encoding of `CUBE_COLOUR` = linear (0.35, 0.18, 0.07) (`deps.visual`)."""


def _rows() -> tuple[ShapeRow, ...]:
    """Returns three shape rows of a two-environment scene, as the built model holds them."""
    return (
        ShapeRow(index=44, world=0, label="/World/envs/env_0/Table/geometry/mesh", colour=(0.4614, 0.4614, 0.4614)),
        ShapeRow(index=45, world=0, label="/World/envs/env_0/Cup_yellow/geometry/mesh", colour=AUTHORED),
        ShapeRow(index=103, world=1, label="/World/envs/env_1/Cup_yellow/geometry/mesh", colour=AUTHORED),
    )


def _refused(cfg: AppearanceCfg, fragment: str) -> None:
    """Asserts that `cfg.verify` refuses the statement, naming `fragment`."""
    with pytest.raises(ValueError, match=fragment):
        cfg.verify()
