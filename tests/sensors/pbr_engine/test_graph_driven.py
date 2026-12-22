"""Check a driven episode across a split near blade contact."""

import numpy as np

from tests.envs.benchmark_graph_a05 import drive, recording


def test_driven_blocks():
    model, tip, nuts, tips, _ = drive(True)
    whole = recording(model, tip)
    split = recording(model, tip)
    end = 230400
    block = whole.render(0, nuts[:end], tips[:end])
    left = split.render(0, nuts[:225789], tips[:225789])
    right = split.render(225789, nuts[225789:end], tips[225789:end])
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
