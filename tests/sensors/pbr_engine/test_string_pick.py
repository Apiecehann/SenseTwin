"""Passivity through progressive entry, deep contact and separation."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.string_pick import Pick


PICK = Pick(0, 1, .00133, 360., .14, .05, 40e-6, 1.)


@pytest.mark.parametrize("depth", [-1, 0, 10, 40, 90])
@pytest.mark.parametrize("target", [-1, 0, 10, 40, 90])
def test_work(depth, target):
    from test_string_bridge import session

    stream = session(pick=PICK, start=[-PICK.radius_m-1e-6, 0., 0.])
    model = stream._state.bridge
    start = np.array([PICK.radius_m - depth * 1e-6, 0., 0.])
    end = np.array([PICK.radius_m - target * 1e-6, 1e-6, 0.])
    stream.render(0, [[0.]], [-start])
    opening = model.energy_j
    block = stream.render(1, [[0.]], [-end])
    step = block.intervals[0]
    assert step.sliding_j >= 0
    assert step.damping_j >= 0
    assert step.pick_force_n @ (start + end) >= 0
    assert block.audit().balanced
    assert block.opening.mechanical_j == pytest.approx(
        opening, abs=1e-18,
    )
    assert block.closing.mechanical_j == pytest.approx(
        model.energy_j, abs=1e-18,
    )


@pytest.mark.parametrize("field", ["progressive_m", "damping_s_m"])
def test_negative_flexure(field):
    from types import SimpleNamespace
    mesh = SimpleNamespace(nodes=[[np.eye(3)]])
    with pytest.raises(ValueError, match="flexure"):
        replace(PICK, **{field: -1}).bind(mesh)
