"""Wood shear ratios belong to material planes, not positional indices."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.impact.panel_fronts import (
    _rail_supported_front,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _block_mode_specs,
    _plate_f,
    _wood_axes,
    _wood_shear_between,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
    _WallBasis,
    _wall_stiffness,
)


def _wood():
    return resolve_si_material("hardwood")


def test_wood_shear_ratios_name_the_material_planes():
    _, shear = _wood_axes(_wood())
    assert shear.lr == pytest.approx(0.075)
    assert shear.rt == pytest.approx(0.011)
    assert shear.lt == pytest.approx(0.069)


def test_isotropic_shear_is_equal_on_every_plane():
    _, shear = _wood_axes(resolve_si_material("steel"))
    expected = 0.5 / (1.0 + 0.3)
    assert shear == pytest.approx((expected, expected, expected))


@pytest.mark.parametrize("first,second,expected", [
    (0, 1, "lr"), (1, 0, "lr"),
    (1, 2, "rt"), (2, 1, "rt"),
    (0, 2, "lt"), (2, 0, "lt"),
])
def test_shear_between_two_principal_axes(first, second, expected):
    _, shear = _wood_axes(_wood())
    assert _wood_shear_between(shear, first, second) == getattr(shear, expected)


def test_block_torsion_uses_the_plane_normal_to_each_axis():
    mat = _wood()
    lengths = (0.3, 0.2, 0.1)
    modes = _block_mode_specs(mat, lengths)
    torsion = [hz for label, hz, axis in modes if label == "torsion"]
    expected = [mat.wave_speed_m_s * math.sqrt(ratio) / (2 * length)
                for ratio, length in zip((0.011, 0.069, 0.075), lengths)]
    np.testing.assert_allclose(torsion, expected, rtol=1.0e-12)


def test_plate_shear_correction_uses_lt_for_x_and_lr_for_y():
    mat = _wood()
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", 1.0, (0.4, 0.2, 0.004), 0.004,
    )
    m, n = 2, 1
    a, b, h = geom.dims_m
    et, glt, glr = 0.043, 0.069, 0.075
    d11 = mat.youngs_pa * h**3 / (12 * (1 - mat.poisson**2 * et))
    d22, d12 = et * d11, mat.poisson * et * d11
    d66 = mat.youngs_pa * glt * h**3 / 12
    kx, ky = m * math.pi / a, n * math.pi / b
    stiffness = (d11 * kx**4 + 2 * (d12 + 2 * d66) * kx**2 * ky**2
                 + d22 * ky**4)
    correction = 1 + h**2 * (kx**2 / glt + ky**2 * et / glr) / (12 * 5 / 6)
    expected = math.sqrt(stiffness / (mat.density_kg_m3 * h * correction))
    expected /= 2 * math.pi
    assert _plate_f(mat, geom, m, n) == pytest.approx(expected, rel=1.0e-12)


def test_wall_transverse_shear_uses_lr_for_x_and_lt_for_z():
    mat = _wood()
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", 1.0, (0.2, 0.4, 0.004), 0.004,
    )
    basis = _WallBasis(
        order=1, coeff=np.eye(1), shape=np.ones(1),
        dx=np.ones(1), dz=np.ones(1), quad=np.ones(1),
        area=0.08, width=0.2, height=0.4,
    )
    stiffness, _, _, _ = _wall_stiffness(mat, geom, basis)
    h = geom.wall_thickness_m
    sx = (5 / 6) * mat.youngs_pa * h * 0.075
    sz = (5 / 6) * mat.youngs_pa * h * 0.069
    assert stiffness[0, 0] == pytest.approx(sx + sz)
    assert stiffness[0, 1] == pytest.approx(-sx)
    assert stiffness[0, 2] == pytest.approx(-sz)

def test_rail_front_uses_one_l_propagating_lt_shear_band():
    mat = _wood()
    geom = SimpleNamespace(dims_m=(0.24, 0.16, 0.018))
    d11 = 1.2e9 * 0.018**3 / (12 * (1 - mat.poisson**2 * 0.043))
    fronts = _rail_supported_front(
        mat, geom, d11, 0.043, 0.018, 45.0, 1.2e9, 0.1, 0.001, 0.006,
    )
    assert len(fronts) == 1
    pressure, low, high = fronts[0]
    assert pressure == pytest.approx(0.1)
    assert low < high
    # An L-propagating front has transverse T motion: G_LT, not G_LR.
    theta = (np.arange(32) + .5) * math.pi / 64
    cx, sy = np.cos(theta)**2, np.sin(theta)**2
    cross = mat.poisson * .043 + 2 * .069 * (1 - mat.poisson**2 * .043)
    rigidity = d11 * (cx**2 + 2 * cross * cx * sy + .043 * sy**2)
    beta = 1 / np.mean(np.sqrt(45.0 / rigidity))
    cs = math.sqrt((5 / 6) * 1.2e9 * .018 * .069 / 45.0)
    expected_low = beta * (math.pi / .16)**2 / (2 * math.pi)
    expected_high = min(
        beta / (2 * math.pi * .018**2
                * math.hypot(1., beta / (cs * .018))),
        343.0 / (2 * .018),
        343.0 / min(.16, 2 * math.sqrt(beta * .001)),
    )
    assert low == pytest.approx(expected_low)
    assert high == pytest.approx(expected_high)
