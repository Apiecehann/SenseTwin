"""The empirical native calibration preserves the recorded seed 42 model."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import empirical_a05 as empirical
from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric


def test_seed42_opening():
    joint = NS(torch=np.array([[0.44]], dtype=np.float32))
    scene = {"ukulele": NS(data=NS(joint_pos=joint))}
    ctx = NS(scene=scene, shaft_zero=0.44, target_hz=443.72483549602936,
             initial_cents=21.868783359291058)
    model = empirical.instrument(ctx)
    wire = model.driven()
    assert wire.preload_n == pytest.approx(35.90195408536617, abs=2e-14)
    assert wire.axial_rigidity_n == 889.510543937414
    assert wire.bending_nm2 == 2.4216924558696096e-05
    assert model.tension_n_rad == 0.644716589169079
    assert model.distances_m.item() == float.fromhex("0x1.19a95f47bdce8p-1")
    assert np.signbit(model.cavities[0].trace[1, :3]).all()


@pytest.mark.parametrize("operation", [900, 901, 902, 903])
def test_incomplete_calibration(operation):
    with pytest.raises(ValueError, match=f"Numeric operation {operation}"):
        numeric(operation, (), [1.0], 1)
