"""A05 encoder and receiver pitch are checked independently."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import (
    aud05_drive, aud05_law as law, empirical_a05 as empirical,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric
from tests.envs.pitch_a05 import fundamental


def test_seed42_opening():
    joint = NS(torch=np.array([[0.44]], dtype=np.float32))
    scene = {"ukulele": NS(data=NS(joint_pos=joint))}
    ctx = NS(scene=scene, shaft_zero=0.44, target_hz=443.72483549602936,
             initial_cents=21.868783359291058)
    model = empirical.instrument(ctx)
    wire = model.driven()
    # Allow for BLAS reduction order. 1 pN here shifts pitch by <3e-11 cents.
    assert wire.preload_n == pytest.approx(35.911629261755145, abs=1e-12)
    assert wire.axial_rigidity_n == 889.510543937414
    assert wire.bending_nm2 == 2.4216924558696096e-05
    assert model.tension_n_rad == 0.6278073333903202
    assert model.distances_m.item() == float.fromhex("0x1.1fadc370957bdp-1")
    vent = model.cavities[0].trace[1]
    assert vent[-1] < 0
    assert not vent[:-1].any()


@pytest.mark.parametrize("operation", [900, 901, 902, 903])
def test_incomplete_calibration(operation):
    with pytest.raises(ValueError, match=f"Numeric operation {operation}"):
        numeric(operation, (), [1.0], 1)


@pytest.mark.parametrize("hz", [388, 424, 440, 460])
@pytest.mark.parametrize("cents", [-23, -15, 15, 23])
def test_encoder_and_final_decay(hz, cents):
    shaft = NS(torch=np.zeros((1, 1)))
    ctx = NS(scene={"ukulele": NS(data=NS(joint_pos=shaft))},
             target_hz=hz, initial_cents=cents, shaft_zero=0.)
    preload = law.initial(ctx)
    start = hz * 2 ** (cents / 1200)
    assert law.pitch(preload, 0) == pytest.approx(start)
    travel = law.correction(start, hz)
    assert abs(travel) > .15
    assert law.pitch(preload, travel) == pytest.approx(hz)
    assert law.correction(hz, start) == pytest.approx(-travel)
    model = empirical.instrument(ctx)
    block = final_stroke(model, travel)
    impacts = [np.any(i.pick_force_n) for i in block.intervals]
    assert any(impacts), "missing contact"
    release = np.flatnonzero(impacts)[-1] + 1
    arrival = release / SR + model.distances_m.item() / C_AIR
    measured = fundamental(block.pressure_pa[:, 0], SR, arrival)
    error = 1200 * np.log2(measured / hz)
    print(hz, cents, "Hz", measured, "cents", error)
    assert abs(error) < 1


def final_stroke(model, travel):
    # Reuse only the final blade gesture. Prescribe a new shaft motion.
    path = Path(__file__).parent / "fixtures" / "seed42.npz"
    with np.load(path, allow_pickle=False) as data:
        blade = data["tip_m"][4103:4126]
    knots = np.pad(blade, ((30, 58), (0, 0)), mode="edge")
    angle = travel * np.minimum(np.arange(len(knots)) / 24, 1)
    nuts, tips = aud05_drive.interpolate(knots, angle, model)
    motion = np.flatnonzero(np.diff(nuts[:, 0]))
    assert len(motion)
    block = model.recorder(knots[0]).render(0, nuts, tips)
    assert not any(np.any(i.pick_force_n)
                   for i in block.intervals[:motion[-1] + 2])
    return block


def test_invalid_inverse():
    with pytest.raises(ValueError, match="unattainable"):
        law.correction(440, -440)
    with pytest.raises(ValueError, match="slack"):
        law.pitch(law.tension(440), -100)
