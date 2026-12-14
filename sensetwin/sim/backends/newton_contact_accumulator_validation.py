"""Host-side validation and reset helpers for acoustic pair captures."""
from __future__ import annotations

import math

import warp as wp


def capacity(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def checked_sequence(index, previous, capacity):
    if previous is not None and index <= previous:
        raise ValueError("substep indices must strictly increase; drain first")
    if index >= capacity:
        raise ValueError("substep index exceeds occupancy mask capacity")


def checked_inputs(contacts, state_pre):
    if contacts is None or contacts.force is None:
        raise RuntimeError("acoustic pair capture needs contact forces")
    if state_pre is None or state_pre.body_qd is None:
        raise RuntimeError("acoustic pair capture needs pre-step velocity")


def checked_dt(dt):
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("acoustic pair capture needs a positive substep")


def checked_substep_index(substep_index):
    if not isinstance(substep_index, int) or substep_index < 0:
        raise ValueError("substep_index must be a non-negative integer")


def checked_time(time_s):
    if time_s is not None and (not math.isfinite(time_s) or time_s < 0.0):
        raise ValueError("time_s must be finite and non-negative")


def reset_array(array, dtype, fill):
    if dtype is wp.int32 and fill == -1:
        array.fill_(-1)
    else:
        array.zero_()


def cpu(array):
    return wp.to_torch(array).detach().cpu().numpy()
