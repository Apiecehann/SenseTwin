"""Differential checks for batched graph radiation projection."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE, PI
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import assembly_radiation
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_calibration import (
    GroupedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    CircularPlateAperture,
    PlateAperture,
    PresetAperture,
    SurfaceAperture,
)

_FREQUENCIES = np.array([180.0, 720.0, 1500.0])
_FACE = faces.panel(
    (0.24, 0.16), (1, 1), back=faces.back_free(0.006),
    receiver=(0.23, -0.17, 0.94), position=(0.1, 0.0, 0.2),
    normal=(0.0, 0.0, 1.0),
)


def _plate():
    return PlateAperture(
        (0.24, 0.16), [(1, 1, 180.0, 0.4), (1, 2, 720.0, 0.7)],
        lambda points, m, n: np.cos(PI * points[:, 0] / 0.24)
        * np.cos(m * n * PI * points[:, 1] / 0.16),
        sides=((0.0, 1.0), (-0.006, -0.8)), receiver=_FACE.receiver,
        position=_FACE.position, normal=_FACE.normal,
    )


def _circular():
    return CircularPlateAperture(
        0.12, [(180.0, 0.4), (720.0, 0.7)],
        lambda index, ratio: (index + 1) * ratio,
        sides=((0.0, 1.0), (-0.006, -0.8)),
    )


def _surface():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.0, 0.08, 0.0]])
    return SurfaceAperture(
        points, np.array([0.2, 0.3, 0.4]),
        [(180.0, 0.4), (720.0, 0.7)],
        lambda index, values: (index + 1) * (1.0 + values[:, 0]),
        sides=((0.0, 1.0), (-0.006, -0.8)), receiver=_FACE.receiver,
    )


def _posed(base):
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0]])
    return PosedAperture(
        base, rotation, np.array([0.4, -0.2, 0.1]),
        np.array([0.31, 0.23, 0.87]), _FREQUENCIES,
    )


def _preset():
    return PresetAperture(_FREQUENCIES, [1.0 + 0.2j, -0.4 + 0.1j, 0.3j])


def _frame():
    frame = object.__new__(FrameAperture)
    frame.surface = _plate()
    frame.inverse = np.array([[1.0, 0.2], [0.0, 1.0]])
    return frame


def _plate_case():
    return _plate(), 2


def _circular_case():
    return _circular(), 2


def _surface_case():
    return _surface(), 2


def _posed_plate_case():
    return _posed(_plate()), 2


def _posed_circular_case():
    return _posed(_circular()), 2


def _boundary_case():
    plate = _plate()
    return BoundaryAperture(plate, plate), 4


def _coordinates_case():
    return _Coordinates([_plate(), _plate()], _surface()), 6


def _grouped_case():
    return GroupedAperture(
        [([0, 2], _plate()), ([1, 3], _surface())], 4), 4


def _frame_case():
    return _frame(), 2


def _preset_case():
    return _preset(), 3


def _missing_case():
    return None, 1


_CASES = [
    pytest.param(case, id=case.__name__)
    for case in (_plate_case, _circular_case, _surface_case,
                 _posed_plate_case, _posed_circular_case, _boundary_case,
                 _coordinates_case, _grouped_case, _frame_case,
                 _preset_case, _missing_case)
]


def _component(aperture, size, name="part"):
    return SimpleNamespace(
        element_id=name, M=np.eye(size), aperture=aperture,
        faces=(_FACE,) * size, radiation_resistance=np.arange(1.0, size + 1.0),
    )


def _scalar_project(aperture, block, frequencies):
    return np.asarray([
        np.dot(block[:, index], aperture.gain_at(float(frequency)))
        for index, frequency in enumerate(frequencies)
    ])


def _scalar_metrics(components, offsets, vectors, frequencies):
    """The pre-vectorization frequency/direction loops, kept as an oracle."""
    blocks, apertures, receiving, spectral = [], [], [], []
    for component in components:
        start = offsets[component.element_id]
        block = vectors[start:start + component.M.shape[0]]
        aperture = getattr(component, "aperture", None)
        local = (block.T @ assembly_radiation._fallback_amplitude(component)
                 if aperture is None else _scalar_project(
                     aperture, block, frequencies))
        blocks.append(block)
        apertures.append(aperture)
        receiving.append(local)
        spectral.append(assembly_radiation._spectral_face(component))
    face = assembly_radiation._component_face(components[0])
    distance = assembly_radiation._far_field_distance([face], frequencies)
    directions, weights = assembly_radiation._direction_set(spectral)
    mean = np.zeros(len(frequencies))
    for direction, weight in zip(directions, weights):
        total = np.zeros(len(frequencies), dtype=complex)
        receiver = distance * np.asarray(direction)
        for aperture, block, local in zip(apertures, blocks, receiving):
            redirected = assembly_radiation._redirect(aperture, receiver)
            total += (local if redirected is None else
                      _scalar_project(redirected, block, frequencies)
                      * distance)
        mean += weight * np.abs(total) ** 2
    return np.sum(receiving, axis=0), mean


def _inputs(components):
    offsets, start = {}, 0
    for component in components:
        offsets[component.element_id] = start
        start += component.M.shape[0]
    rng = np.random.default_rng(4815)
    vectors = (rng.normal(size=(start, len(_FREQUENCIES)))
               + 1j * rng.normal(size=(start, len(_FREQUENCIES))))
    return offsets, vectors


@pytest.mark.parametrize("factory", _CASES)
def test_vectorized_metrics_match_scalar_reference(factory):
    aperture, size = factory()
    components = [_component(aperture, size)]
    offsets, vectors = _inputs(components)
    expected = _scalar_metrics(components, offsets, vectors, _FREQUENCIES)
    actual = assembly_radiation.radiation_metrics(
        components, offsets, vectors, _FREQUENCIES)
    np.testing.assert_allclose(
        actual[0], expected[0], rtol=2.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(
        actual[1], expected[1], rtol=2.0e-12, atol=1.0e-14)
    old_effective = 4.0 * PI * expected[1] / AIR_IMPEDANCE
    new_effective = 4.0 * PI * actual[1] / AIR_IMPEDANCE
    np.testing.assert_allclose(
        new_effective, old_effective, rtol=2.0e-12, atol=1.0e-14)


def test_mixed_live_preset_and_missing_components_match_scalar_reference():
    components = [
        _component(*_plate_case(), "plate"),
        _component(*_posed_circular_case(), "posed"),
        _component(*_preset_case(), "preset"),
        _component(*_missing_case(), "missing"),
    ]
    offsets, vectors = _inputs(components)
    expected = _scalar_metrics(components, offsets, vectors, _FREQUENCIES)
    actual = assembly_radiation.radiation_metrics(
        components, offsets, vectors, _FREQUENCIES)
    np.testing.assert_allclose(
        actual[0], expected[0], rtol=2.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(
        actual[1], expected[1], rtol=2.0e-12, atol=1.0e-14)


def test_live_projection_does_not_call_scalar_gain_at(monkeypatch):
    aperture, size = _posed_plate_case()
    components = [_component(aperture, size)]
    offsets, vectors = _inputs(components)
    expected = _scalar_metrics(components, offsets, vectors, _FREQUENCIES)

    def reject(*_args):
        raise AssertionError("live radiation used scalar gain_at")

    monkeypatch.setattr(PlateAperture, "gain_at", reject)
    actual = assembly_radiation.radiation_metrics(
        components, offsets, vectors, _FREQUENCIES)
    np.testing.assert_allclose(
        actual[0], expected[0], rtol=2.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(
        actual[1], expected[1], rtol=2.0e-12, atol=1.0e-14)


def test_cancelled_receiving_gain_uses_scalar_reference(monkeypatch):
    aperture, size = _boundary_case()
    component = _component(aperture, size)
    block = np.zeros((size, 1))
    block[0, 0], block[2, 0] = 1.0, -1.0
    original = PlateAperture.gain_at
    calls = []

    def counted(self, frequency):
        calls.append(frequency)
        return original(self, frequency)

    monkeypatch.setattr(PlateAperture, "gain_at", counted)
    gain, _ = assembly_radiation.radiation_metrics(
        [component], {component.element_id: 0}, block, _FREQUENCIES[:1])
    assert calls == [180.0, 180.0]
    assert gain[0] == 0.0
