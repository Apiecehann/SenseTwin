"""Scale-aware numerical zero rejection before assembled band selection."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    keep_in_band,
    solve_modes,
)


def _solved(diagonal):
    return solve_modes(np.eye(len(diagonal)), np.diag(diagonal),
                       np.eye(len(diagonal)))


def test_numerical_zero_is_removed_before_band_selection():
    modes = _solved([0.0, 1.0e-20, 1.0])
    assert modes.omega2.size == 1
    assert keep_in_band(modes.frequency_hz).tolist() == [True]
    np.testing.assert_array_equal(modes.omega2, [1.0])


def test_zero_tolerance_scales_with_the_spectrum():
    modes = _solved([0.0, 1.0e-40, 1.0e-20])
    assert modes.omega2.size == 1
    np.testing.assert_allclose(modes.omega2, [1.0e-20], rtol=1.0e-12)


def test_ordinary_positive_modes_survive_zero_rejection():
    modes = _solved([1.0e-12, 1.0])
    np.testing.assert_allclose(modes.omega2, [1.0e-12, 1.0], rtol=1.0e-12)


def test_negative_eigenvalue_is_rejected_at_the_system_scale():
    with pytest.raises(ValueError, match="negative eigenvalue"):
        _solved([-1.0e-14, 1.0])


def test_one_support_keeps_only_the_rigid_plates_positive_modes():
    plate = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="free", thickness_m=0.004, rigid_body=True,
        ports=(PortSpec("center", "point"),), max_modes=3,
    )
    support = JunctionSpec(
        "foot", "support", ("plate.center",), stiffness_n_m=1.0e6,
    )
    compiled = compile_assembly(AssemblySpec((plate,), (support,)))
    assert compiled.diagnostics.n_coordinates == 6
    assert compiled.diagnostics.n_modes == 4
    assert compiled.bank.frequency_hz.size == 4
    assert np.all(compiled.bank.frequency_hz > 0.0)
    assert "plate:plate_heave" in compiled.bank.labels
    assert not any("tilt" in label for label in compiled.bank.labels)
