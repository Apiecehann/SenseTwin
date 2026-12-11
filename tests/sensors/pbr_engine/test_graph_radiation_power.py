"""H3: coherent far-field power, live receivers and graph/body parity."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.body.gains import (
    _far_field_m,
    _radiated_power,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    assembly_radiation,
    compile_assembly,
    drive_calibration,
    flat_table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import PresetAperture
from sensetwin.sensors.audio.pbr_engine.physics.sided_kernel import (
    FREE,
    power_spec,
)

_FREQUENCIES = np.array([300.0])
_GroupedAperture = drive_calibration.GroupedAperture


class _DirectionalAperture:
    """A compact multipole with an independently known solid-angle mean."""

    def __init__(self, directivity=1.0, base=0.0, receiver=(0.0, 0.0, 1.0)):
        self.directivity = float(directivity)
        self.base = float(base)
        self.receiver = np.asarray(receiver, dtype=float)

    def gain_at(self, frequency_hz):
        distance = float(np.linalg.norm(self.receiver))
        normal = self.receiver[2] / distance
        value = (self.base + self.directivity * normal) / distance
        return np.array([value], dtype=complex)

    def with_receiver(self, receiver):
        out = _DirectionalAperture(self.directivity, self.base, receiver)
        out.receiver = np.asarray(receiver, dtype=float)
        return out


def _component(name, aperture, face=None):
    return SimpleNamespace(
        element_id=name,
        M=np.eye(1),
        aperture=aperture,
        faces=() if face is None else (face,),
        radiation_resistance=np.array([1.0]),
    )


def _metrics(*components, frequencies=_FREQUENCIES):
    offsets = {}
    start = 0
    for component in components:
        offsets[component.element_id] = start
        start += component.M.shape[0]
    vectors = np.ones((start, 1))
    return assembly_radiation.radiation_metrics(
        components, offsets, vectors, frequencies)


@pytest.mark.parametrize(
    "face",
    [None, faces.panel((0.02, 0.02), (1, 1))],
    ids=["no-face", "no-back-face"],
)
def test_no_spectral_face_redirects_live_aperture_over_full_space(face):
    component = _component("dipole", _DirectionalAperture(), face)
    gain, mean = _metrics(component)
    assert gain[0] == pytest.approx(1.0)
    assert mean[0] == pytest.approx(1.0 / 3.0, rel=1.0e-12)


def test_grouped_components_sum_coherently_before_the_directional_mean():
    nested = _GroupedAperture([([0], _DirectionalAperture())], 1)
    grouped = _GroupedAperture([([0], nested)], 1)
    first = _component("a", grouped)
    second = _component("b", _DirectionalAperture(directivity=2.0))
    gain, mean = _metrics(first, second)
    assert gain[0] == pytest.approx(3.0)
    assert mean[0] == pytest.approx(3.0, rel=1.0e-12)
    assert mean[0] != pytest.approx(5.0 / 3.0, rel=1.0e-3)


def test_grouped_receiver_redirect_is_recursive_and_non_mutating():
    inner = _GroupedAperture([([0], _DirectionalAperture())], 1)
    grouped = _GroupedAperture([([0], inner)], 1)
    redirected = grouped.with_receiver((4.0, 0.0, 0.0))
    assert redirected is not None
    assert redirected.gain_at(300.0)[0] == pytest.approx(0.0)
    assert grouped.gain_at(300.0)[0] == pytest.approx(1.0)
    fixed = _GroupedAperture([([0], PresetAperture([300.0], [1.0]))], 1)
    assert fixed.with_receiver((0.0, 0.0, 4.0)) is None


def test_only_a_fixed_preset_keeps_its_receiving_fallback():
    fixed = _component("fixed", PresetAperture([300.0], [1.0]))
    live = _component("live", _DirectionalAperture())
    gain, mean = _metrics(fixed, live)
    assert gain[0] == pytest.approx(2.0)
    assert mean[0] == pytest.approx(4.0 / 3.0, rel=1.0e-12)


@pytest.mark.parametrize(
    "back", [None, faces.back_free(0.008)],
    ids=["no-back", "free-back"],
)
def test_real_aperture_components_cancel_coherently(back):
    face = faces.panel((0.30, 0.20), (1, 1), back=back)
    rows = [((1, 1), 300.0, 1.0)]
    positive = faces.aperture(face, rows)
    opposite = faces.aperture(replace(face, receiver=face.receiver), rows)
    opposite.normal_sign = -1.0
    gain, mean = _metrics(
        _component("a", positive, face),
        _component("b", opposite, face),
    )
    assert abs(gain[0]) <= 1.0e-12
    assert mean[0] <= 1.0e-20


def test_non_redirectable_presets_use_the_coherent_fallback():
    first = _component("a", PresetAperture([300.0], [1.0]))
    second = _component("b", PresetAperture([300.0], [-1.0]))
    gain, mean = _metrics(first, second)
    assert gain[0] == 0.0
    assert mean[0] == 0.0


@pytest.mark.parametrize(
    ("first_back", "second_back", "expected"),
    [(faces.back_blocked(0.004), faces.back_free(0.004), "upper"),
     (faces.back_free(0.004), faces.back_blocked(0.004), "full")],
)
def test_mixed_environments_use_the_first_declared_direction_set(
        first_back, second_back, expected):
    aperture = _DirectionalAperture(base=1.0)
    first = _component(
        "a", aperture, faces.panel((0.02, 0.02), back=first_back))
    second = _component(
        "b", aperture, faces.panel((0.02, 0.02), back=second_back))
    _, mean = _metrics(first, second)
    back = faces.back_blocked(0.004) if expected == "upper" else (
        faces.back_free(0.004))
    directions, weights = power_spec(back)
    wanted = sum(
        weight * abs(2.0 * (1.0 + direction[2])) ** 2
        for direction, weight in zip(directions, weights)
    )
    assert mean[0] == pytest.approx(wanted, rel=1.0e-12)


def test_compact_free_dipole_matches_body_power_and_axial_third():
    face = faces.panel((0.02, 0.02), (1, 1), back=faces.back_free(0.004))
    rows = [((1, 1), 100.0, 1.0)]
    aperture = faces.aperture(face, rows)
    component = _component("plate", aperture, face)
    _, mean = _metrics(component, frequencies=np.array([100.0]))
    body_power = _radiated_power(face, rows)[0]
    distance = _far_field_m(face, rows)
    axis = faces.aperture(
        replace(face, receiver=(0.0, 0.0, distance)), rows
    ).gain_modal()[0] * distance
    assert mean[0] == pytest.approx(body_power, rel=1.0e-12)
    assert mean[0] / abs(axis) ** 2 == pytest.approx(
        1.0 / 3.0, rel=5.0e-2)


def test_graph_and_body_radiation_loss_match_on_the_same_free_table_face():
    dims = (0.60, 0.40, 0.030)
    spec = flat_table_scene(
        dims_m=dims, support="table_resting", max_modes=4)
    element = replace(
        spec.elements[0], environment=FREE,
        face_receiver=faces.TABLE_RECEIVER)
    compiled = compile_assembly(replace(spec, elements=(element,)))
    graph = compiled.bank
    component = build_component(element)
    assert all(record.coordinate == "length" and record.unit == "kg"
               for record in compiled.mode_inertia)
    masses = [record.value for record in compiled.mode_inertia]
    body_eta = np.array([
        2.0 * _radiated_power(
            face, [(face.order, float(frequency), float(mass))])[0]
        / (AIR_IMPEDANCE * frequency)
        for face, frequency, mass in zip(
            compiled.mode_faces, graph.frequency_hz, masses)
    ])
    np.testing.assert_allclose(
        graph.loss_eta - component.damping_eta, body_eta,
        rtol=1.0e-9, atol=1.0e-13)
