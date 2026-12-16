"""Statistical texture shaping avoids random envelope dropouts."""
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_texture as texture_module,
)


def _dropout_count(values, sample_rate):
    width = round(0.010 * sample_rate)
    rms = np.sqrt(np.maximum(np.convolve(
        values ** 2, np.ones(width) / width, mode="same"), 1.e-24))
    level = 20.0 * np.log10(rms)
    context = median_filter(
        level, size=round(0.401 * sample_rate) | 1, mode="nearest")
    deficit = context - level
    peaks, _ = signal.find_peaks(
        deficit, distance=round(0.12 * sample_rate), prominence=2.0)
    valid = [index for index in peaks
             if 0.15 < index / sample_rate
             < len(values) / sample_rate - 0.15]
    return (sum(deficit[index] >= 8.0 for index in valid),
            float(np.max(deficit[valid])))


def test_asperity_shaping_suppresses_deep_random_dropouts():
    sample_rate = 48000
    count = 6 * sample_rate
    seed = 123456789
    shaped = texture_module.bounded_texture_window(
        seed, 0, count, 1232.2612386411595, sample_rate, pad=96000,
        stations=texture_module.station_noise(seed),
        grain_depth=0.5244496584300109, available=True)
    count, deepest = _dropout_count(shaped, sample_rate)
    assert count == 0
    assert deepest < 8.0


def test_texture_is_positive_unit_mean_amplitude():
    sample_rate = 48000
    seed = 74
    depth = 0.5244496584300109
    texture = texture_module.bounded_texture_window(
        seed, 0, 2 * sample_rate, 1232.2612386411595, sample_rate,
        pad=96000, stations=texture_module.station_noise(seed),
        grain_depth=depth, available=True)
    assert np.min(texture) > 0.0
    np.testing.assert_allclose(np.mean(texture), 1.0, rtol=0.0, atol=0.02)
    assert np.max(texture) <= 1.0 + depth


def test_bounded_texture_slices_are_window_independent():
    sample_rate = 48000
    seed = 73
    full = texture_module.bounded_texture_window(
        seed, 0, 2 * sample_rate, 300.0, sample_rate, pad=96000,
        stations=texture_module.station_noise(seed), grain_depth=0.35,
        available=True)
    first = texture_module.bounded_texture_window(
        seed, 0, sample_rate, 300.0, sample_rate, pad=96000,
        stations=texture_module.station_noise(seed), grain_depth=0.35,
        available=True)
    second = texture_module.bounded_texture_window(
        seed, sample_rate, 2 * sample_rate, 300.0, sample_rate, pad=96000,
        stations=texture_module.station_noise(seed), grain_depth=0.35,
        available=True)
    np.testing.assert_allclose(first, full[:sample_rate], rtol=0.0,
                               atol=1.e-12)
    np.testing.assert_allclose(second, full[sample_rate:], rtol=0.0,
                               atol=1.e-12)
