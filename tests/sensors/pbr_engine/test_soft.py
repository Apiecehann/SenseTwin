"""Geometry-derived soft radiation and explicit unsupported disablement."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.deform import (
    flexural_release, surface_radiation_efficiency,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.soft_deform import (
    deforming_pressure,
)
from sensetwin.sensors.audio.pbr_engine.render.soft import SoftMixin


def test_surface_efficiency_is_derived_and_bounded():
    material = resolve_si_material("wood_medium")
    small = surface_radiation_efficiency(material, 0.01, 0.001, 500.0)
    large = surface_radiation_efficiency(material, 0.04, 0.001, 500.0)
    assert 0.0 < small < large < 1.0


def test_flexural_release_derives_efficiency_when_none_is_supplied():
    material = resolve_si_material("wood_medium")
    event = type("Event", (), {"time_s": 0.0, "energy_j": 0.01})()
    derived = flexural_release((event,), 4800, SR, material, 0.1, 0.001)
    assert np.any(derived != 0.0)
    assert np.all(np.isfinite(derived))


def test_unresolved_soft_radiation_is_explicitly_disabled():
    obs = CausalSceneObservation(
        "soft_deform_fracture", 0.01, 480, 1, soft_submode="wood_fan_snap",
        primary_material="wood_medium", contact_mu=0.35,
        power_w_48k=np.full(480, 0.01))
    pressure = deforming_pressure(
        obs, resolve_si_material("wood_medium"), SR)
    assert np.all(pressure == 0.0)


def test_soft_finalize_does_not_apply_a_second_pressure_limiter():
    source = np.array([0.25, -2.0, 0.5])
    metadata = {"mechanism": "test"}

    class _Renderer(SoftMixin):
        def _deformation_sources(self, obs):
            return source, metadata

    obs = CausalSceneObservation(
        "soft_deform_fracture", 0.01, len(source), 1,
        soft_submode="wood_fan_snap", primary_material="wood_medium",
        power_w_48k=np.zeros(len(source)))
    pcm, meta = _Renderer()._render_soft_deform_fracture(obs)
    np.testing.assert_array_equal(pcm, source)
    assert meta is metadata
