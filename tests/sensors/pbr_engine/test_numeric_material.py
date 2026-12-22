"""Independent references for native strip and geometry calculations."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from sensetwin.sensors.audio.pbr_engine.evidence.usd.usda_bounds import measure
from sensetwin.sensors.audio.pbr_engine.material.preset.library import (
    PBRAcousticLibrary,
)
from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric


def test_roughness_with_reverse_travel():
    seed = 7
    x = np.array([-9., 0., 5., 16376., 16380.])
    field = np.random.default_rng(seed).standard_normal(16384)
    scan = gaussian_filter1d(field, 2., mode="wrap")
    scale = np.sqrt(np.mean(np.diff(scan)**2))
    slope, curvature = PBRAcousticLibrary().spatial_profile(
        "missing", x, np.ones_like(x), seed, 4.)
    center = x.astype(int)+seed
    mirrored = np.r_[scan, scan[-2:0:-1]]
    left, right = mirrored[center-1], mirrored[center+1]
    np.testing.assert_allclose(slope, (right-left)/2/scale, atol=1e-12)
    expected = (right-2*mirrored[center]+left)/scale
    np.testing.assert_allclose(curvature, expected, atol=1e-12)


def test_log_energy_grain_cells():
    scan = np.random.default_rng(11).standard_normal(8192)
    dh = np.diff(scan, prepend=scan[0]).reshape(-1, 256)
    energy = np.log(np.sqrt(np.mean(dh*dh, axis=1)+1e-24)+1e-15)
    energy -= gaussian_filter1d(energy, 12., mode="wrap")
    expected = np.clip(energy/(2.2*energy.std()), -1., 1.)
    np.testing.assert_allclose(numeric(601, [256], scan, 32), expected,
                               atol=1e-12)


def test_scaled_shear_uses_volume_determinant():
    xf = np.eye(4)
    xf[1, 0] = 1.
    result = measure("Sphere", 2, 2., 0., xf, scale=(-1., 2., 4.))
    np.testing.assert_allclose(result[3:6], [2., 4.*np.sqrt(2.), 8.])
    assert result[6] == pytest.approx(4.)
    assert result[8] == pytest.approx(4.*np.pi*64./3.)


@pytest.mark.parametrize("op", range(600, 637))
def test_material_rejects_truncated_data(op):
    with pytest.raises(ValueError):
        numeric(op, [0.], [1., 2.], 7)
