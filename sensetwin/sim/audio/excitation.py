"""Shared pure excitation, duration and spectrum formulas for online audio."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "DT_MAX",
    "DT_MIN",
    "DEFAULT_DT",
    "elapsed_duration",
    "excitation",
    "friction_spectrum",
    "linear_spectrum",
    "normalize_duration",
    "resolve_excitation_config",
    "sanitize_excitation",
    "step_energy",
    "validate_threshold",
]

DT_MIN = 1.0e-4
DT_MAX = 0.25
DEFAULT_DT = 1.0 / 30.0


def validate_threshold(value: float) -> float:
    """Return one finite, non-negative impulse threshold."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("impulse threshold must be finite and non-negative")
    return float(value)


def resolve_excitation_config(
    material: str | None,
    threshold: float | None,
    default_material: str,
    default_threshold: float,
) -> tuple[str, float]:
    """Resolve optional overrides against the sensor's physical settings."""
    selected = default_material if material is None else material
    force = default_threshold if threshold is None else threshold
    return str(selected), validate_threshold(force)


def sanitize_excitation(values: Any, xp: Any) -> Any:
    """Map non-finite values to zero and clamp negatives to zero."""
    clean = xp.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return xp.maximum(clean, xp.zeros_like(clean))


def normalize_duration(value: Any, xp: Any) -> Any:
    """Clamp duration with explicit NaN and infinity boundary semantics."""
    clean = xp.nan_to_num(
        value, nan=DEFAULT_DT, posinf=DT_MAX, neginf=DT_MIN
    )
    lower = xp.full_like(clean, DT_MIN)
    upper = xp.full_like(clean, DT_MAX)
    return xp.minimum(xp.maximum(clean, lower), upper)


def elapsed_duration(current: float, previous: float, xp: Any) -> Any:
    """Return a normalized elapsed duration, defaulting for invalid clocks."""
    if previous < 0.0 or not math.isfinite(current):
        return normalize_duration(xp.asarray(float("nan")), xp)
    if not math.isfinite(previous):
        return normalize_duration(xp.asarray(float("nan")), xp)
    return normalize_duration(xp.asarray(current - previous), xp)


def excitation(
    force: Any,
    speed: Any,
    previous_force: Any,
    threshold: float,
    xp: Any,
) -> tuple[Any, Any]:
    """Return positive force-rise impulse and thresholded activity."""
    zero = xp.zeros_like(force)
    rise = xp.maximum(force - previous_force, zero)
    impulse = xp.where(
        rise > threshold,
        xp.clip(0.0025 * rise * (0.12 + speed), 1.0e-4, 0.5),
        zero,
    )
    moving = (force > 0.25) & (speed > 0.015)
    activity = xp.where(
        moving, xp.clip(force * speed / 1.5, 0.0, 1.0), zero
    )
    return impulse, activity


def step_energy(
    energy: Any,
    impulse: Any,
    activity: Any,
    duration: Any,
    decay: float,
    xp: Any,
) -> Any:
    """Advance exponentially decaying source energy for one duration."""
    driven = energy * xp.exp(-decay * duration)
    return driven + impulse * 28.0 + activity * 0.45


def friction_spectrum(n_mels: int, xp: Any, **kwargs: Any) -> Any:
    """Return the shared linear friction weighting across Mel bins."""
    return xp.linspace(0.2, 1.0, n_mels, **kwargs)


def linear_spectrum(
    energy: Any,
    activity: Any,
    material: Any,
    friction: Any,
    xp: Any,
) -> Any:
    """Combine material energy and friction activity into linear power."""
    linear = energy[:, None] * material
    linear = linear + friction * activity[:, None] * 0.35
    floor = xp.full_like(linear, 1.0e-8)
    return xp.maximum(linear, floor)
