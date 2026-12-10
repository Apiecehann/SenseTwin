"""PCM dtype normalization at the measurement boundary."""
import numpy as np
import pytest

from scripts.measure_single_tap import _normalized_samples, measure


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_signed_pcm_measurement_matches_normalized_float(dtype):
    scale = 1 << (np.dtype(dtype).itemsize * 8 - 1)
    pcm = np.array([-scale, -scale // 2, 0, scale // 2], dtype=dtype)
    expected = pcm.astype(float) / scale
    assert measure(pcm, 48000, 0.0) == measure(expected, 48000, 0.0)


def test_pcm24_int32_is_left_justified_like_scipy_wav_reads_it():
    pcm24 = np.array([-8388608, -4194304, 0, 4194304], dtype=np.int32)
    pcm = pcm24 << 8
    expected = pcm.astype(float) / float(1 << 31)
    assert measure(pcm, 48000, 0.0) == measure(expected, 48000, 0.0)


def test_uint8_uses_the_silent_midpoint_and_matches_float():
    pcm = np.array([0, 64, 128, 192, 255], dtype=np.uint8)
    expected = (pcm.astype(float) - 128.0) / 128.0
    assert measure(pcm, 48000, 0.0) == measure(expected, 48000, 0.0)


def test_float_samples_are_not_rescaled():
    samples = np.array([-1.0, -0.25, 0.0, 0.5, 1.0])
    assert _normalized_samples(samples) is samples


def test_unsupported_sample_dtype_is_rejected():
    with pytest.raises(ValueError, match="float or PCM"):
        _normalized_samples(np.array([True, False]))
