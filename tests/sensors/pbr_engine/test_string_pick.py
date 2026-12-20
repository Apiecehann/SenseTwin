"""Passivity through progressive entry, deep contact and separation."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.string_pick import Pick


PICK = Pick(0, 1, .00133, 360., .14, .05, 40e-6, 1.)


@pytest.mark.parametrize("depth", [-1, 0, 10, 40, 90])
@pytest.mark.parametrize("target", [-1, 0, 10, 40, 90])
def test_work(depth, target):
    start = np.array([PICK.radius_m - depth * 1e-6, 0., 0.])
    end = np.array([PICK.radius_m - target * 1e-6, 1e-6, 0.])
    force, slide, heat = PICK.resolve(start, end, 1 / 48000)
    stored = PICK.stored_j(end) - PICK.stored_j(start)
    assert slide >= 0
    assert heat >= 0
    assert force @ (start + end) >= 0
    assert abs(force @ (end - start) + stored + slide + heat) < 1e-18


def test_damping_on_both_strokes():
    old = np.array([.00130, 0., 0.])
    new = np.array([.00129, 0., 0.])
    loading, loss = PICK.reaction(old, new, 1 / 48000)
    unloading, recovered = PICK.reaction(new, old, 1 / 48000)
    assert loss == recovered > 0
    assert loading[0] > unloading[0] > 0


@pytest.mark.parametrize("field", ["progressive_m", "damping_s_m"])
def test_negative_flexure(field):
    from types import SimpleNamespace
    mesh = SimpleNamespace(nodes=[[np.eye(3)]])
    with pytest.raises(ValueError, match="flexure"):
        replace(PICK, **{field: -1}).bind(mesh)
