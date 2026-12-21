"""Opt-in trajectory checks for the driven graph diagnostic."""

import os

import numpy as np
import pytest


def test_driven_blocks():
    lib = os.getenv("PBR_GRAPH_BENCH")
    if not lib:
        pytest.skip("Set PBR_GRAPH_BENCH to the diagnostic library")
    from tests.sensors.pbr_engine.graph_driven_trials import (
        SOURCE, Diagnostic, drive, episode,
    )
    if not SOURCE.exists():
        pytest.skip("Requires seed 42 strict audio archive")
    data = drive(SOURCE)
    model, nuts = episode(data, True)
    whole = Diagnostic(lib, model, data["start"])
    split = Diagnostic(lib, model, data["start"])
    tips = data["tips"]
    end = 230400
    block = whole.render(nuts[:end], tips[:end])
    left = split.render(nuts[:225789], tips[:225789])
    right = split.render(nuts[225789:end], tips[225789:end])
    pressure = np.vstack((left.pressure_pa, right.pressure_pa))
    np.testing.assert_array_equal(block.pressure_pa, pressure)
    np.testing.assert_array_equal(block.tension_n, right.tension_n)
    assert block.closing == right.closing
    audit = block.audit()
    assert audit.contact_j > 0
    assert audit.actuator_j < 0
    assert audit.dissipated_j > 0
    assert audit.radiated_j > 0
    assert audit.losses_valid
    assert np.max(abs(pressure)) > 0
