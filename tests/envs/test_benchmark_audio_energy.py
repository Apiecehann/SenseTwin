"""Separate A04 rigid dissipation from the prescribed modal balance."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud04_graph_render import render_graph
from sensetwin.envs.sim2real_bench.audio_archive import ARCHIVE
from sensetwin.envs.sim2real_bench.audio_replay import replay
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render.solved_modal import (
    PointLoad, SourceBalance,
)
from tests.envs.test_benchmark_audio_ports import _paired_archive


def test_spin_without_surface_motion_does_no_modal_work(tmp_path):
    _, _, work = _paired_archive(tmp_path)
    row = replace(deepcopy(work[0]), friction_work_j=0., rolling_work_j=0.,
                  spin_work_j=1e-6, slip_speed_m_s=0.)
    point, = row.surfaces
    point["work"] = [0., 0., 1e-6]
    point["force"] = -point["load"] * np.asarray(point["normal"])
    for face in point["faces"]:
        face["before"] = face["after"] = [0.] * len(face["before"])
    pressure, _, _, info = render_graph(1/30, 42, [], [row])
    assert not pressure.any()
    assert "rendered_work_j" not in info
    assert info["measured_dissipation_j"] == 1e-6
    assert info["undriven_free_couple_j"] == 1e-6
    block, = info["modal_blocks"]
    assert block["input_work_j"] == block["closing_j"] == 0.
    assert block["damping_j"] == block["residual_j"] == 0.


def _check(block):
    supplied = block["opening_j"] + block["input_work_j"]
    accounted = block["closing_j"] + block["damping_j"]
    assert block["damping_j"] >= 0.
    np.testing.assert_allclose(supplied, accounted, atol=1e-13, rtol=1e-10)
    assert abs(block["residual_j"]) <= 1e-13 + 2e-10 * accounted


def test_combined_source_replay_and_decay(tmp_path):
    preview, hits, work = _paired_archive(tmp_path)
    wave, replayed = replay(tmp_path / ARCHIVE, 1)
    mix, _, _, report = render_graph(2/30, 42, hits, work)
    np.testing.assert_array_equal(wave, preview.pressure)
    np.testing.assert_array_equal(mix[:1600], wave)
    active, tail = report["modal_blocks"]
    assert replayed["modal_blocks"] == [active]
    assert active["input_work_j"] > 0.
    assert active["closing_j"] == tail["opening_j"]
    assert tail["input_work_j"] == 0.
    assert tail["opening_j"] > tail["closing_j"] > 0.
    _check(active)
    _check(tail)


def test_fractional_load_and_trial_match_held_force():
    from sensetwin.envs.sim2real_bench.aud04_graph import compile_scene
    from sensetwin.sensors.audio.pbr_engine.physics.linear_response import (
        ModalResponse,
    )

    bank = compile_scene().assembly.bank
    response = ModalResponse(bank, np.eye(len(bank.mass_kg)))
    force = np.ones(len(bank.mass_kg))
    load = PointLoad(.5, (0., 0., 0.), force, np.ones(1))
    source = SourceBalance(bank)
    source.observe(0, 1, [load, load])
    trial = source.trial()
    trial.observe(1, 2, [])
    assert len(source.blocks) == 1
    first, second = trial.blocks
    expected = response.at(response.rest(), 2 / SR, force)
    actual = first["input_work_j"] + second["input_work_j"]
    assert actual == pytest.approx(force @ expected.state.q, rel=1e-9)
    assert second["closing_j"] == pytest.approx(expected.energy_j, rel=1e-9)
    _check(first)
    _check(second)
    boundary = replace(load, sample=np.nextafter(1., 0.))
    aligned = SourceBalance(bank)
    aligned.observe(0, 1, [replace(load, sample=0.)])
    aligned.observe(1, 2, [boundary])
    assert aligned.blocks == trial.blocks
