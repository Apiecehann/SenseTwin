"""Zero-mean unit-variance band-limited statistical texture contracts."""
import numpy as np
from scipy.signal import welch

from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_texture as texture_module,
)


def _texture(count=4 * 48000, seed=123456789, cutoff=1200.0):
    return texture_module.texture_window(seed, 0, count, cutoff, 48000,
                                         pad=96000)


def test_texture_is_zero_mean_unit_variance_without_peak_normalization():
    values = _texture()
    assert abs(np.mean(values)) < 0.02
    assert abs(np.std(values) - 1.0) < 0.05
    assert np.max(np.abs(values)) > 2.0


def test_texture_psd_is_band_limited_and_has_no_tile_modulation():
    sample_rate = 48000
    values = _texture()
    frequencies, power = welch(values, sample_rate, nperseg=8192)
    band = power[(frequencies >= 100.0) & (frequencies <= 1200.0)].sum()
    high = power[frequencies >= 3000.0].sum()
    assert band > 10.0 * high
    assert power[frequencies < 20.0].sum() < 0.01 * band


def test_absolute_texture_slices_are_window_independent():
    full = _texture(count=6 * 48000, seed=73, cutoff=300.0)
    first = texture_module.texture_window(73, 48000, 96000, 300.0, 48000)
    second = texture_module.texture_window(73, 96000, 144000, 300.0, 48000)
    np.testing.assert_allclose(first, full[48000:96000], rtol=0.0, atol=1.e-12)
    np.testing.assert_allclose(second, full[96000:144000], rtol=0.0,
                               atol=1.e-12)


def test_compatibility_texture_entry_has_no_dropout_envelope():
    sample_rate = 48000
    values = texture_module.bounded_texture_window(
        74, 0, 2 * sample_rate, 1232.2612386411595, sample_rate, pad=96000,
        stations=texture_module.station_noise(74),
        grain_depth=0.5244496584300109, available=True)
    assert np.min(values) < 0.0
    assert abs(np.mean(values)) < 0.02
    assert abs(np.std(values) - 1.0) < 0.05


def test_station_process_does_not_repeat_at_legacy_station_count():
    count = 4 * texture_module.STATION_COUNT
    values = texture_module.station_values(71, np.arange(count))
    first = values[1024:texture_module.STATION_COUNT]
    repeated = values[texture_module.STATION_COUNT + 1024:
                      2 * texture_module.STATION_COUNT]
    assert abs(np.corrcoef(first, repeated)[0, 1]) < 0.1
