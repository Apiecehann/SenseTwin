"""Native forced banks reject non-finite derived coefficients before writes."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_forced_coefficients,
)
from test_native_forced import _case, _invoke_audio, _invoke_energy, _outputs
from test_native_parity import native_lib


@pytest.mark.parametrize("rt60", [1.0e-320, 1.0e-300])
def test_nonfinite_derived_values_have_no_energy_writes(native_lib, rt60):
    modes, quad, iq, iv, radiation, forcing = _case()
    modes = np.array([[100.0, rt60, 1.0, 1.0]])
    radiation = np.asarray([0.0])
    outputs = _outputs(fill=0.25)
    assert _invoke_energy(
        native_lib, modes, quad, iq, iv, radiation, forcing, outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


def test_nonfinite_coefficients_have_no_audio_writes(native_lib):
    modes, quad, iq, iv, _, forcing = _case()
    modes = np.array([[100.0, 1.0e-300, 1.0, 1.0]])
    audio = np.full(len(forcing[0]), 0.25)
    assert _invoke_audio(
        native_lib, modes, quad, iq, iv, None, None, 0, forcing, audio) == -2
    np.testing.assert_array_equal(audio, 0.25)


@pytest.mark.parametrize("rt60,mass", [(1.0e-320, 1.0),
                                       (1.0e-300, 1.0),
                                       (0.2, 1.0e308)])
def test_cpu_and_native_share_finite_boundaries(native_lib, rt60, mass):
    modes = np.array([[100.0, rt60, mass, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        modal_forced_coefficients.forced_coefficients(modes, 48000.0)
    _, quad, iq, iv, radiation, forcing = _case()
    outputs = _outputs(fill=0.25)
    assert _invoke_energy(
        native_lib, modes, quad, iq, iv, radiation, forcing, outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)
