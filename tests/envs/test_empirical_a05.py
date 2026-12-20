"""Empirical A05 factory, settled reference and unilateral contact."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_sensing import (
    LINE_DENSITY,
    SCALE,
    TENSION_PER_RAD,
)
from sensetwin.envs.sim2real_bench.empirical_a05 import RATIO, instrument


def model(angle):
    position = NS(torch=np.array([[angle]]))
    ukulele = NS(data=NS(joint_pos=position))
    ctx = NS(scene={"ukulele": ukulele}, target_hz=440, initial_cents=20)
    return instrument(ctx)


def test_opening_tension():
    data = model(0.2)
    initial = 440 * 2 ** (20 / 1200)
    expected = (2 * SCALE * initial) ** 2 * LINE_DENSITY
    assert data.driven().preload_n == pytest.approx(
        (expected + 0.2 * TENSION_PER_RAD) * RATIO
    )
    assert "empirical" in data.reference
    assert "v3" in data.reference
    assert data.pick.progressive_m > 0
    assert data.pick.damping_s_m > 0
    assert data.cavities[0].state is not model(0).cavities[0].state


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
