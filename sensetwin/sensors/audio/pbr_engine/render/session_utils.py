"""Small validation and array helpers for bounded render sessions."""
from __future__ import annotations

from dataclasses import fields

import numpy as np


def _channels(audio):
    values = np.asarray(audio)
    return values[None, :] if values.ndim == 1 else values


def _require_shape(values, expected) -> None:
    if values.shape != expected:
        raise ValueError("render core shape mismatch")


def _zero_tail_drives(observation, first: int) -> None:
    for item in fields(observation):
        if not item.name.endswith("_48k"):
            continue
        value = np.asarray(getattr(observation, item.name))
        setattr(observation, item.name, _zero_drive(value, first))


def _zero_drive(value, first: int):
    if not value.size:
        return value
    value = value.copy()
    value[..., first:] = 0
    return value


def _tail_events(observation, first: int, sample_rate: int) -> tuple:
    return tuple(event for event in getattr(observation, "events", ())
                 if event.time_s >= first / sample_rate)


def _validate_seek(sample: int, state) -> None:
    if sample < 0 or (state is None and sample != 0):
        raise ValueError("seek requires explicit replay state")
