"""Streaming energy merge, conservation and source contribution reports."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import _renderer as _native_renderer, native_lib
from test_prepared_automatic_pairwise import _forbidden, _measured_observation
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared
from sensetwin.sensors.audio.pbr_engine.render.metrics import MetricsReducer
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)


def _renderer():
    renderer = object.__new__(PBRPhysicalRenderer)
    renderer._ensure_stream_state()
    return renderer


def _modal_row(input_work=10.0, radiated=4.0, loss=3.0, vibration=3.0):
    return {"input_work_j": input_work, "radiated_energy_j": radiated,
            "nonradiative_loss_j": loss, "vibration_energy_j": vibration}


def _pair_row(allowance=100.0):
    return {"W_allowance": allowance, "R_tex": allowance,
            "R_mod": 0.0, "L_mod": 0.0, "V_mod": 0.0,
            "W_unradiated": 0.0}


def _impact_metadata():
    return {
        "modal_energy": {"A": _modal_row()},
        "friction_input_work_j": 0.0, "impact_input_work_j": 10.0,
        "friction_radiated_energy_j": 0.0,
        "impact_radiated_energy_j": 4.0,
        "friction_loss_energy_j": 0.0, "impact_loss_energy_j": 3.0,
        "friction_unradiated_energy_j": 0.0,
        "impact_unradiated_energy_j": 3.0,
    }


def test_modal_energy_only_accumulates_conserved_totals():
    renderer = _renderer()
    renderer._accumulate_energy({"modal_energy": {
        "A": _modal_row(), "B": _modal_row(2.0, 1.0, 0.5, 0.5)}})
    energy = renderer._stream_energy
    assert energy["input_work_j"] == pytest.approx(12.0)
    assert energy["radiated_energy_j"] == pytest.approx(5.0)
    assert energy["loss_energy_j"] == pytest.approx(3.5)
    assert energy["unradiated_energy_j"] == pytest.approx(3.5)
    assert energy["energy_balance_residual_j"] == pytest.approx(0.0)


@pytest.mark.parametrize("nested", [True, False])
def test_modal_energy_ignores_pair_energy_without_double_counting(nested):
    renderer = _renderer()
    metadata = {"modal_energy": {"A": _modal_row()}}
    pair_energy = {"pair_energy": (_pair_row(),)}
    metadata["energy" if nested else "pair_energy"] = (
        pair_energy if nested else pair_energy["pair_energy"])
    renderer._accumulate_energy(metadata)
    energy = renderer._stream_energy
    assert energy["input_work_j"] == pytest.approx(10.0)
    assert energy["radiated_energy_j"] == pytest.approx(4.0)
    assert energy["loss_energy_j"] == pytest.approx(3.0)
    assert energy["unradiated_energy_j"] == pytest.approx(3.0)
    assert energy["energy_balance_residual_j"] == pytest.approx(0.0)


def test_impact_only_streaming_energy_is_nonzero():
    renderer = _renderer()
    metadata = _impact_metadata()
    obs = SimpleNamespace(n_samples=8, microphones=())
    renderer._prepare_window = lambda observation: None
    renderer._render_spatial_window = lambda observation: (
        np.zeros(observation.n_samples, dtype=np.float32), metadata)
    audio, returned = renderer.render_stream_window(obs)
    assert audio.shape == (8,)
    assert returned is metadata
    energy = renderer._stream_energy
    assert energy["radiated_energy_j"] == pytest.approx(4.0)
    assert energy["impact_radiated_energy_j"] == pytest.approx(4.0)
    assert energy["friction_radiated_energy_j"] == 0.0
    assert energy["energy_balance_residual_j"] == pytest.approx(0.0)


def test_pair_energy_remains_friction_and_shared_rows_replace_totals():
    renderer = _renderer()
    renderer._accumulate_energy({"pair_energy": ({
        "W_allowance": 6.0, "R_tex": 1.0, "R_mod": 2.0,
        "L_mod": 1.0, "V_mod": 0.5, "W_unradiated": 1.5},)})
    energy = renderer._stream_energy
    assert energy["input_work_j"] == pytest.approx(6.0)
    assert energy["radiated_energy_j"] == pytest.approx(3.0)
    assert energy["friction_radiated_energy_j"] == pytest.approx(3.0)
    assert energy["impact_radiated_energy_j"] == 0.0
    assert energy["energy_balance_residual_j"] == pytest.approx(0.0)
    renderer._accumulate_energy({
        "pair_energy": (_pair_row(2.0),), "impact_allowance_shared": True})
    assert renderer._stream_energy["input_work_j"] == pytest.approx(2.0)
    assert renderer._stream_energy["radiated_energy_j"] == pytest.approx(2.0)
    assert renderer._stream_energy["friction_input_work_j"] == 2.0


@pytest.mark.parametrize("metadata", [
    {},
    {"modal_energy": {"A": _modal_row(0.0, 0.0, 0.0, 0.0)}},
    {"pair_energy": (_pair_row(0.0),)},
])
def test_zero_energy_boundaries_stay_zero(metadata):
    renderer = _renderer()
    renderer._accumulate_energy(metadata)
    assert set(renderer._stream_energy.values()) == {0.0}


def test_metrics_report_conservation_and_source_contributions():
    renderer = _renderer()
    renderer._accumulate_energy(_impact_metadata())
    metrics = MetricsReducer()
    metrics.add(np.zeros((1, 1), dtype=np.float32), 0,
                energy=renderer._stream_energy)
    report = metrics.as_dict()
    assert report["input_work_j"] == pytest.approx(
        report["radiated_energy_j"] + report["loss_energy_j"]
        + report["unradiated_energy_j"])
    assert report["impact_radiated_energy_j"] == pytest.approx(4.0)
    assert report["friction_radiated_energy_j"] == 0.0
    assert report["energy_balance_residual_j"] == pytest.approx(0.0)


def test_real_impact_only_metadata_accumulates_streaming_energy(
        native_lib, monkeypatch):
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    renderer = _native_renderer(native_lib)
    plan = prepare_source_plan(renderer, _measured_observation())
    try:
        metadata = plan.reference_metadata()
        assert metadata["impact_input_work_j"] > 0.0
        assert metadata["impact_radiated_energy_j"] > 0.0
        renderer._ensure_stream_state()
        renderer._accumulate_energy(metadata)
        energy = renderer._stream_energy
        assert energy["impact_radiated_energy_j"] == pytest.approx(
            metadata["impact_radiated_energy_j"])
        assert energy["friction_radiated_energy_j"] == 0.0
        assert energy["radiated_energy_j"] == pytest.approx(sum(
            row["radiated_energy_j"]
            for row in metadata["modal_energy"].values()))
    finally:
        plan.close()
