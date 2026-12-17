"""Granular public entry validates and resolves authored contact friction."""
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from granular_fixtures import fixture, solve


def test_missing_contact_mu_uses_authored_material_prior():
    obs = solve(fixture())
    expected = math.sqrt(
        resolve_si_material("mineral_stone").mu_dynamic
        * resolve_si_material("glass").mu_dynamic
    )
    assert obs.contact_mu == pytest.approx(expected)
    assert obs.contact_mu_source == "material_prior[mineral_stone,glass]"


@pytest.mark.parametrize(
    "source", ["observation", "legacy_default", "material_prior[steel,glass]"]
)
def test_explicit_contact_mu_and_source_are_preserved(source):
    obs = solve(fixture(), contact_mu=0.41, contact_mu_source=source)
    assert obs.contact_mu == pytest.approx(0.41)
    assert obs.contact_mu_source == source


def test_explicit_zero_friction_is_preserved_for_authored_contact():
    obs = solve(fixture(), contact_mu=0.0)
    assert obs.contact_mu == 0.0
    assert obs.contact_mu_source == "observation"


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf, True, "bad"])
def test_invalid_contact_mu_fails_before_scene_stages(value):
    data = fixture()
    data["samples"] = []
    with pytest.raises(ValueError, match="contact_mu"):
        solve(data, contact_mu=value)


def test_missing_authored_materials_fail_before_scene_stages():
    data = fixture()
    data["samples"] = []
    with pytest.raises(ValueError, match="cannot be resolved"):
        solve(data, primary_material="", secondary_material="")


def test_material_contact_resolution_is_prefix_causal():
    data = fixture()
    full = solve(data)
    cut = 0.87135
    for sample in data["samples"]:
        if sample["time_s"] > cut:
            sample["rotation"] = np.eye(3).tolist()
    data["watts"][data["times"] > cut] = 10.0
    prefix = solve(data, cut)
    assert prefix.contact_mu == full.contact_mu
    assert prefix.contact_mu_source == full.contact_mu_source
    np.testing.assert_array_equal(
        prefix.power_w_48k, full.power_w_48k[:prefix.n_samples]
    )
    np.testing.assert_array_equal(
        prefix.aux_power_w_48k, full.aux_power_w_48k[:prefix.n_samples]
    )
