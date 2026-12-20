"""Empirical A05 factory, settled reference and unilateral contact."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_sensing import (
    LINE_DENSITY,
    SCALE,
    TENSION_PER_RAD,
)
from sensetwin.envs.sim2real_bench.empirical_a05 import (
    RATIO,
    instrument,
    nylon,
)

from tests.envs.pitch_a05 import fundamental


def model(angle, cents=20, zero=0):
    position = NS(torch=np.array([[angle]]))
    ukulele = NS(data=NS(joint_pos=position))
    ctx = NS(scene={"ukulele": ukulele}, target_hz=440, initial_cents=cents,
             shaft_zero=zero)
    return instrument(ctx)


def test_opening_tension():
    data = model(0.2)
    initial = 440 * 2 ** (20 / 1200)
    expected = (2 * SCALE * initial) ** 2 * LINE_DENSITY
    old = nylon(expected + 0.2 * TENSION_PER_RAD, progressive=True)
    assert "v3" in old.reference
    assert old.pick == data.pick
    assert old.tension_n_rad == data.tension_n_rad == TENSION_PER_RAD * RATIO
    preload = data.driven().preload_n
    assert 0 < preload - old.driven().preload_n < 0.15
    assert preload == pytest.approx(model(1.2, zero=1).driven().preload_n)
    assert "empirical" in data.reference
    assert "v4" in data.reference
    assert data.pick.progressive_m > 0
    assert data.pick.damping_s_m > 0
    assert data.cavities[0].state is not model(0).cavities[0].state


@pytest.mark.parametrize("cents", [-23, 0, 23])
def test_stationary_free_decay(cents):
    data = model(0, cents)
    start = np.array([0, -0.002, 0.00065])
    recorder = data.recorder(start)
    sweep = np.linspace(start, start + [0, 0.004, 0], 801)[1:]
    tips = np.vstack([sweep, np.tile(sweep[-1], (11200, 1))])
    block = recorder.render(0, np.zeros((len(tips), 1)), tips)
    hz = fundamental(block.pressure_pa.ravel(), 48000, 800 / 48000)
    assert abs(1200 * np.log2(hz / 440) - cents) < 0.1


def test_frequency_refinement():
    t = np.arange(12000) / 48000
    signal = np.exp(-5 * t) * np.sin(2 * np.pi * 441.37 * t)
    assert fundamental(signal, 48000, 0) == pytest.approx(441.37, abs=0.001)
    with pytest.raises(ValueError, match="fundamental"):
        fundamental(signal * 0, 48000, 0)
    with pytest.raises(ValueError, match="230 ms"):
        fundamental(signal, 48000, 0.05)


def test_contact():
    data = model(0)
    start = np.array([0, -0.002, 0.00065])
    recorder = data.recorder(start)
    nut = np.zeros((800, 1))
    rest = recorder.render(0, nut, np.tile(start, (800, 1)))
    assert not rest.pressure_pa.any()
    sweep = np.linspace(start, start + [0, 0.004, 0], 801)[1:]
    block = recorder.render(800, nut, sweep)
    assert sum(i.pick_work_j for i in block.intervals) > 0
    assert block.pressure_pa.any()
    assert block.closing.radiated_j > 0
    from tests.envs.revoice_a05 import balance
    from tests.envs.compare_a05 import energy
    energy(np.array([balance(rest), balance(block)]))


def test_transverse_loss_rises_with_mode_order():
    from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Mesh

    data = model(0)
    mesh = Mesh(data.body, data.strings)
    nodes = mesh.nodes[0][:, 1, :mesh.ndof]
    phase = np.arange(1, len(nodes) + 1) * np.pi / data.driven().spans
    first = np.sin(phase) @ nodes
    fifth = np.sin(5 * phase) @ nodes
    low = first @ mesh.resistance @ first
    high = fifth @ mesh.resistance @ fifth
    assert high > 20 * low > 0
    assert np.linalg.eigvalsh(mesh.resistance).min() > -1e-12


def test_selector_is_opt_in():
    from sensetwin.envs.sim2real_bench.aud05_tuning import tuning
    from sensetwin.envs.sim2real_bench.strict_audio import selected

    task = tuning()
    spec = "sensetwin.envs.sim2real_bench.empirical_a05:instrument"
    assert selected(task, spec).strict_calibration is instrument
    assert selected(task, None) is task
    assert getattr(task, "strict_calibration", None) is None


def test_diagnostic_refuses_bad_physics():
    from tests.envs.diagnostic_a05 import summarize

    row = np.array([[0.1, 0, 0, 1, 0, 0, 1, 0.0]])
    assert summarize(row)["max_abs_energy_residual_j"] == 0
    row[0, 6] *= 2
    with pytest.raises(ValueError, match="energy imbalance"):
        summarize(row)
    row[0, 1] = 0.01
    with pytest.raises(ValueError, match="penetration"):
        summarize(row)
