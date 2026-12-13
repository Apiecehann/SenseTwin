"""Numerical error and causality audits for the FP32 radiation experiment."""
from __future__ import annotations

import math

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_fp32_experiment as fp32,
    radiation_readout_delay_warp as readout,
)


def _number(value):
    value = value.item()
    if isinstance(value, complex):
        return dict(real=value.real, imag=value.imag)
    return float(value)


def _relative_worst(actual, expected, difference):
    peak = float(np.max(np.abs(expected)))
    mask = np.abs(expected) > peak * 1.0e-3
    if not np.any(mask):
        return None
    relative = np.zeros_like(difference)
    relative[mask] = difference[mask] / np.abs(expected[mask])
    index = np.unravel_index(np.argmax(relative), relative.shape)
    return dict(max_relative=float(relative[index]),
                worst_index=[int(item) for item in index],
                worst_expected=_number(expected[index]),
                worst_actual=_number(actual[index]))


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def errors(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    difference = np.abs(actual - expected)
    index = np.unravel_index(np.argmax(difference), difference.shape)
    norm = np.linalg.norm(expected)
    expected_rms = np.sqrt(np.mean(np.abs(expected) ** 2))
    return dict(
        max_abs=float(difference.max()),
        p95_abs=float(np.percentile(difference, 95)),
        max_relative_to_peak=_ratio(difference.max(),
                                    np.max(np.abs(expected))),
        rms_relative=_ratio(np.sqrt(np.mean(difference ** 2)), expected_rms),
        normalized_l2=_ratio(np.linalg.norm(difference), norm),
        worst_index=[int(item) for item in index],
        worst_expected=_number(expected[index]),
        worst_actual=_number(actual[index]),
        relative_worst=_relative_worst(actual, expected, difference),
    )


def phase_sensitivity():
    rows = []
    for distance in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        for frequency in (1000.0, 20000.0):
            wave = 2.0 * math.pi * frequency / C_AIR
            exact = wave * distance
            cast_phase = wave * np.float32(distance)
            full32 = np.float32(wave) * np.float32(distance)
            error = abs((full32 - exact + math.pi) % (2.0 * math.pi) - math.pi)
            exact_gain = np.exp(-1j * exact) / distance
            gain32 = np.complex64(np.cos(full32) / distance
                                  - 1j * np.sin(full32) / distance)
            rows.append(dict(
                distance_m=distance, frequency_hz=frequency,
                exact_phase_rad=exact, fp32_phase_rad=float(full32),
                unwrapped_phase_error_rad=float(abs(full32 - exact)),
                cast_only_phase_rad=float(cast_phase),
                wrapped_phase_error_rad=float(error),
                complex_gain_abs_error=float(abs(gain32 - exact_gain)),
            ))
    return rows


def _motion_tensors(torch, motion, dtype):
    return tuple(torch.tensor(value, dtype=dtype, device="cuda")
                 for value in motion)


def _support(value):
    nonzero = np.flatnonzero(value != 0.0)
    return dict(first_nonzero=int(nonzero[0]) if len(nonzero) else None,
                last_nonzero=int(nonzero[-1]) if len(nonzero) else None,
                support_samples=int(len(nonzero)))


def _impulse_output(torch, delay, dtype):
    function = (readout.fused_modal_readout_delayed if dtype == torch.float64
                else fp32.fused_readout_fp32)
    samples = max(16, int(delay) + 4)
    motion = np.zeros((1, samples))
    motion[0, 0] = 1.0
    velocity, accel = _motion_tensors(torch, (motion, motion), dtype)
    delay = torch.tensor([[delay]], dtype=dtype, device="cuda")
    real = torch.ones((1, 1), dtype=dtype, device="cuda")
    imag = torch.zeros_like(real)
    value = function((real, imag), velocity, accel, delay).cpu().numpy()
    return dict(**_support(value), peak_abs=float(np.max(np.abs(value))))


def impulse_causality(torch, delay):
    return dict(delay_samples=delay,
                fp64=_impulse_output(torch, delay, torch.float64),
                fp32=_impulse_output(torch, delay, torch.float32))
