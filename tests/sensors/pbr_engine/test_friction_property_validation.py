"""Friction properties fail before render-time numerical fallbacks."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.evidence.friction_validation import (
    resolve_observation_contact,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide.stages import (
    _validate_contact,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_contact import (
    source_tangential_contact,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_geometry as geometry,
    statistical_friction_plans as plans,
)
from test_friction_source import _source
from test_statistical_friction import OBJECTS, _chunk, _row


def _hold():
    return ContactRecord.sustained(
        0.0, 0.1, 1.0, port_a="specimen.e.p", port_b="table.t.p")


def _auto_observation(**fields):
    return CausalSceneObservation(
        "group_impact", 0.1, 4800, 1,
        group_objects=OBJECTS, group_holds=(_hold(),),
        group_auto_measured=True, **fields,
    )


@pytest.mark.parametrize("value", [None, 0.0, -0.1, np.nan, np.inf])
def test_automatic_observation_rejects_invalid_contact_mu(value):
    with pytest.raises(ValueError, match="contact_mu") as caught:
        _auto_observation(contact_mu=value)
    message = str(caught.value)
    assert "specimen.e.p" in message
    assert "table.t.p" in message
    assert "wood" in message


def test_automatic_observation_requires_explicit_contact_mu():
    with pytest.raises(ValueError, match="contact_mu is required") as caught:
        _auto_observation()
    assert "specimen.e.p" in str(caught.value)


def test_statistical_observation_requires_explicit_contact_mu():
    source = _source()
    with pytest.raises(ValueError, match="contact_mu is required") as caught:
        CausalSceneObservation(
            "slide", 0.1, 4800, 1, friction_sources=(source,))
    message = str(caught.value)
    assert source.port_a in message
    assert source.material_a in message


def test_explicit_contact_mu_records_observation_source():
    observation = _auto_observation(contact_mu=0.4)
    assert observation.contact_mu == 0.4
    assert observation.contact_mu_source == "observation"


def test_authored_observation_resolves_material_mu_with_provenance():
    observation = CausalSceneObservation(
        "slide", 0.1, 4800, 1,
        primary_material="hardwood", secondary_material="hardwood")
    resolve_observation_contact(observation)
    assert observation.contact_mu == pytest.approx(0.33)
    assert observation.contact_mu_source == "material_prior[hardwood,hardwood]"


def test_material_mu_provenance_survives_dataclass_restoration():
    observation = CausalSceneObservation(
        "slide", 0.1, 4800, 1,
        primary_material="hardwood", secondary_material="hardwood")
    resolve_observation_contact(observation)
    restored = replace(observation)
    assert restored.contact_mu == pytest.approx(0.33)
    assert restored.contact_mu_source == observation.contact_mu_source


def test_authored_observation_rejects_unresolvable_material_mu():
    observation = CausalSceneObservation(
        "slide", 0.1, 4800, 1,
        primary_material="", secondary_material="")
    with pytest.raises(ValueError, match="cannot be resolved"):
        resolve_observation_contact(observation)


@pytest.mark.parametrize("impulse", [0.0, -0.1])
def test_automatic_observation_rejects_nonpositive_measured_preload(impulse):
    preload = MeasuredContactPreload(
        "specimen.e.p", "table.t.p", (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, impulse),
        (0.0, 0.0, 0.0), 0.1, 0.0, 0.1,
    )
    with pytest.raises(ValueError, match="preload") as caught:
        _auto_observation(contact_mu=0.3, group_preloads=(preload,))
    assert "specimen.e.p" in str(caught.value)


def test_unknown_authored_element_fails_during_property_validation():
    hold = ContactRecord.sustained(
        0.0, 0.1, 1.0, port_a="specimen.missing.p", port_b="table.t.p")
    with pytest.raises(ValueError, match="unknown element") as caught:
        observation = CausalSceneObservation(
            "group_impact", 0.1, 4800, 1,
            group_objects=OBJECTS, group_holds=(hold,))
        resolve_observation_contact(observation)
    assert "specimen.missing.p" in str(caught.value)


def test_statistical_element_lookup_never_selects_first_element():
    with pytest.raises(ValueError, match="unknown element") as caught:
        geometry.member_element(OBJECTS, "specimen", "specimen.missing.p")
    assert "specimen.missing.p" in str(caught.value)


@pytest.mark.parametrize("value", [None, 0.0, -0.1, np.nan, np.inf])
def test_source_contact_rejects_invalid_mu_with_source_identity(value):
    source = _source()
    observation = SimpleNamespace(contact_mu=value)
    with pytest.raises(ValueError, match="contact_mu") as caught:
        source_tangential_contact(observation, source)
    assert source.source_id in str(caught.value)
    assert source.material_a in str(caught.value)


def test_source_contact_rejects_missing_mu_attribute():
    with pytest.raises(ValueError, match="contact_mu is required"):
        source_tangential_contact(SimpleNamespace(), _source())


@pytest.mark.parametrize("value", [None, True, 0.0, -1.0, np.nan, np.inf])
def test_measured_preload_never_falls_back_to_gravity(value):
    body = geometry.body_geometry(OBJECTS[0], OBJECTS[0].spec.elements[0])
    with pytest.raises(ValueError, match="preload"):
        plans.PairPlanCache().get_or_compile(
            ("specimen.e.p", "table.t.p"), body, body,
            value, contact_mu=0.3)


@pytest.mark.parametrize("value", [None, True, -1.0, np.nan, np.inf])
def test_slide_contact_validation_rejects_invalid_mu(value):
    state = SimpleNamespace(contact_mu=value, contact_kd=None, preload_n=None)
    with pytest.raises(ValueError, match="contact_mu"):
        _validate_contact(state)


def test_slide_contact_validation_preserves_explicit_zero_friction():
    state = SimpleNamespace(contact_mu=0.0, contact_kd=None, preload_n=None)
    _validate_contact(state)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_slide_contact_validation_rejects_invalid_preload(value):
    state = SimpleNamespace(contact_mu=0.3, contact_kd=None, preload_n=value)
    with pytest.raises(ValueError, match="preload"):
        _validate_contact(state)


def test_silent_statistical_chunk_needs_no_mu_or_plan():
    renderer = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk((_row(power=0.0, force=0.0),)), pcm)
    np.testing.assert_array_equal(pcm, 0.0)
    assert renderer.cache.compiles == 0
