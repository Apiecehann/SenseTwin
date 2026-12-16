"""Scalar energy and measured friction activity for render windows."""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_activity,
)

MIN_ACTIVE_ROW_POWER_W = 1.e-12
MIN_ACTIVE_ROW_SLIP_SPEED_M_S = 1.e-6


def active_friction(window) -> bool:
    """Report whether any measured source row is active in this window."""
    rows = (row for chunk in getattr(window, "friction_chunks", ())
            for row in getattr(chunk, "rows", ()))
    above_noise_floor = (
        row for row in rows
        if row.power_w > MIN_ACTIVE_ROW_POWER_W
        and row.slip_speed_m_s > MIN_ACTIVE_ROW_SLIP_SPEED_M_S
    )
    measured = statistical_friction_activity.row_activity_metrics(
        above_noise_floor)
    return measured["active_samples"] > 0


def window_energy(window, renderer, cursor) -> dict:
    energy = chunk_energy(window)
    source = getattr(renderer, "_stream_energy", energy)
    for name, value in source.items():
        previous = cursor.get(name, 0.0)
        energy[name] = energy.get(name, 0.0) + float(value) - previous
        cursor[name] = float(value)
    return energy


def chunk_energy(window) -> dict:
    energy = {}
    for chunk in getattr(window, "friction_chunks", ()):
        for name in ("energy_balance_residual_j", "radiated_energy_j"):
            energy[name] = energy.get(name, 0.0) + float(
                getattr(chunk, name, 0.0))
    return energy
