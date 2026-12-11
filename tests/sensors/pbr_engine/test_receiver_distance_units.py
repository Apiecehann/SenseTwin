"""Pressure-per-force coefficients state their one-metre SI scale."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import panel_fronts
from sensetwin.sensors.audio.pbr_engine.physics.impact import volume


def _volume(monkeypatch, distance):
    monkeypatch.setattr(volume, "RECEIVER_DISTANCE_M", distance)
    material = resolve_si_material("open_cell_foam")
    geometry = SimpleNamespace(
        dims_m=(0.1, 0.1, 0.02), area_m2=0.01, is_static=False,
    )
    bank = SimpleNamespace(
        labels=("compression",), frequency_hz=np.array([100.0]),
        rt60_s=np.array([0.1]),
    )
    other = SimpleNamespace(area_m2=0.01)
    return volume._compression_radiator(
        material, geometry, other, 0.01, bank, 0.005, None,
    ).pressure_per_n


def test_volume_pressure_per_force_scales_inversely_with_distance(monkeypatch):
    near = _volume(monkeypatch, 1.0)
    far = _volume(monkeypatch, 2.0)
    assert far == pytest.approx(near / 2.0, rel=1.0e-15)


def test_panel_front_pressure_per_force_scales_inversely(monkeypatch):
    geometry = SimpleNamespace(contact_model="plate", is_static=True)
    law = SimpleNamespace(tau_c_s=0.001)
    arguments = (geometry, law, 0.002, 2.0, 1.0, 10.0, 0.5)
    monkeypatch.setattr(panel_fronts, "RECEIVER_DISTANCE_M", 1.0)
    near = panel_fronts._front_pressure(*arguments)
    monkeypatch.setattr(panel_fronts, "RECEIVER_DISTANCE_M", 2.0)
    far = panel_fronts._front_pressure(*arguments)
    assert far == pytest.approx(near / 2.0, rel=1.0e-15)
