"""Rigid member poses preserve mechanics and redirect live apertures."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, PI

from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
    default_receiver,
    pose_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    frame3d_element,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.radiation_model import (
    assembly_radiation_source,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scenes import (
    flat_plate_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ObjectPose,
    namespaced,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    PresetAperture,
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture,
    project_aperture_track,
)

_ROTATION = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
_POSE = ObjectPose((0.4, -0.2, 0.1), _ROTATION)
_RECEIVER = np.asarray((0.31, 0.23, 0.87))
_FREQUENCY = 220.0
_MODEL_KINDS = (
    "shell", "circular", "sphere", "rod", "beam", "thick_plate", "wall",
    "frame3d", "air_column", "duct",
)


def _element(kind: str) -> ElementSpec:
    builders = {
        "shell": lambda: ElementSpec(
            "shell", kind, "hardwood", (0.08, 0.12, 0.002),
            boundary="free", thickness_m=0.002, max_modes=2,
            ports=(PortSpec("p", "point", position=(0.08, 0.0, 0.0)),),
        ),
        "circular": lambda: ElementSpec(
            "circular", "plate", "hardwood", (0.10, 0.10, 0.004),
            planform="circular", thickness_m=0.004, max_modes=2,
            ports=(PortSpec("p", "point"),),
        ),
        "sphere": lambda: ElementSpec(
            "sphere", "solid", "hardwood", (0.08, 0.08, 0.08),
            solid_basis="sphere", max_modes=2,
            ports=(PortSpec("p", "point"),),
        ),
        "rod": lambda: ElementSpec(
            "rod", kind, "hardwood", (0.20, 0.008, 0.008), max_modes=2,
            ports=(PortSpec("p", "point", position=(0.1, 0.0, 0.0)),),
        ),
        "beam": lambda: ElementSpec(
            "beam", kind, "hardwood", (0.20, 0.01, 0.004), max_modes=2,
            ports=(PortSpec("p", "point", position=(0.1, 0.0, 0.0)),),
        ),
        "thick_plate": lambda: ElementSpec(
            "tread", kind, "hardwood", (0.30, 0.20, 0.02),
            thickness_m=0.02, max_modes=2,
            ports=(PortSpec("p", "point"),),
        ),
        "wall": lambda: ElementSpec(
            "wall", kind, "hardwood", (0.30, 0.40, 0.004),
            boundary="clamped", thickness_m=0.004, max_modes=2,
            ports=(PortSpec("p", "point"),),
        ),
        "frame3d": lambda: frame3d_element(
            "hardwood", (0.20, 0.16, 0.12), (0.01, 0.008), samples=2,
        ),
        "air_column": lambda: ElementSpec(
            "air", kind, "air", (0.12, 0.08, 0.08), max_modes=1,
            ports=(PortSpec("volume", "volume"),),
        ),
        "duct": lambda: ElementSpec(
            "duct", kind, "air", (0.08, 0.04, 0.03), max_modes=1,
            ports=(PortSpec("volume", "volume"),),
        ),
    }
    return replace(builders[kind](), face_receiver=tuple(_RECEIVER))


def _posed(element: ElementSpec) -> ElementSpec:
    spec = AssemblySpec((element,), ())
    return namespaced("member", spec, _POSE).elements[0]


def _plate_wrapper(kind: str):
    frame = kind == "frame_boundary"
    port = PortSpec(
        "edge", "frame_line" if frame else "line",
        position=(0.0, -0.1, 0.0), direction=(1.0, 0.0, 0.0),
        length_m=0.30, samples=4,
    )
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        thickness_m=0.004, max_modes=2, ports=(port,),
        rigid_body=kind != "boundary", frame_boundary=frame,
        face_receiver=tuple(_RECEIVER),
    )
    named = frozenset() if kind == "rigid" else frozenset({"edge"})
    return element, named


@pytest.mark.parametrize("kind", ["rigid", "boundary", "frame_boundary"])
def test_plate_wrappers_are_covariant_and_keep_the_receiver_fixed(kind):
    element, named = _plate_wrapper(kind)
    plain = build_component(element, named)
    posed = build_component(_posed(element), named)
    local = np.asarray(_ROTATION).T @ (_RECEIVER - _POSE.position)
    expected = project_aperture(
        plain.aperture, [_FREQUENCY], local)[0]
    expected *= np.exp(2j * PI * _FREQUENCY / C_AIR)
    np.testing.assert_allclose(
        posed.aperture.gain_at(_FREQUENCY), expected,
        rtol=2.0e-13, atol=1.0e-14,
    )
    redirected = posed.aperture.with_receiver(_RECEIVER)
    np.testing.assert_array_equal(
        redirected.reference_receiver, _RECEIVER)
    np.testing.assert_allclose(
        redirected.gain_at(_FREQUENCY), expected,
        rtol=2.0e-13, atol=1.0e-14,
    )

def test_identity_pose_returns_the_original_component():
    element = flat_plate_scene().elements[0]
    component = build_component(element)
    identity = replace(
        element,
        group_face_rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                             (0.0, 0.0, 1.0)),
        group_face_position=(0.0, 0.0, 0.0),
    )
    assert pose_component(identity, component) is component


@pytest.mark.parametrize("kind", _MODEL_KINDS)
def test_model_gain_changes_while_mechanics_stay_bitwise(kind):
    plain = build_component(_element(kind))
    posed = build_component(_posed(_element(kind)))
    np.testing.assert_array_equal(plain.M, posed.M)
    np.testing.assert_array_equal(plain.K, posed.K)
    np.testing.assert_array_equal(plain.damping_eta, posed.damping_eta)
    np.testing.assert_array_equal(
        plain.radiation_resistance, posed.radiation_resistance)
    assert plain.port_maps.keys() == posed.port_maps.keys()
    for name in plain.port_maps:
        np.testing.assert_array_equal(
            plain.port_maps[name], posed.port_maps[name])
    assert not np.array_equal(
        plain.aperture.gain_at(_FREQUENCY),
        posed.aperture.gain_at(_FREQUENCY),
    )


@pytest.mark.parametrize("kind", _MODEL_KINDS)
def test_posed_gain_is_the_base_gain_at_the_inverse_receiver(kind):
    element = _element(kind)
    plain = build_component(element)
    posed = build_component(_posed(element))
    if kind == "circular":
        np.testing.assert_array_equal(
            default_receiver(plain.aperture), (0.0, 0.0, 1.0))
    local = np.asarray(_ROTATION).T @ (_RECEIVER - _POSE.position)
    expected = project_aperture(
        plain.aperture, [_FREQUENCY], local)[0]
    expected *= np.exp(2j * PI * _FREQUENCY / C_AIR)
    np.testing.assert_allclose(
        posed.aperture.gain_at(_FREQUENCY), expected,
        rtol=2.0e-13, atol=1.0e-14,
    )

def test_gain_modal_uses_matching_frequency_coordinate_diagonal():
    base = SurfaceAperture(
        np.zeros((2, 3)), np.ones(2),
        [(_FREQUENCY, 1.0), (2.0 * _FREQUENCY, 1.0)],
        lambda index, points: np.full(len(points), index + 1.0),
    )
    posed = PosedAperture(
        base, np.eye(3), np.zeros(3), _RECEIVER,
        np.asarray([_FREQUENCY, 2.0 * _FREQUENCY]),
    )
    expected = project_aperture(
        base, posed.frequencies, _RECEIVER)
    expected *= np.exp(2j * PI * posed.frequencies / C_AIR)[:, None]
    indices = np.arange(2)
    np.testing.assert_allclose(
        posed.gain_modal(), expected[indices, indices],
        rtol=2.0e-13, atol=1.0e-14,
    )

def test_gain_modal_rejects_mismatched_frequency_coordinate_counts():
    base = SurfaceAperture(
        np.zeros((2, 3)), np.ones(2),
        [(_FREQUENCY, 1.0), (2.0 * _FREQUENCY, 1.0)],
        lambda index, points: np.ones(len(points)),
    )
    posed = PosedAperture(
        base, np.eye(3), np.zeros(3), _RECEIVER, np.asarray([_FREQUENCY]),
    )
    with pytest.raises(ValueError, match="frequencies must match"):
        posed.gain_modal()


def test_moving_sampler_is_transformed_with_the_member_pose():
    base = SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(_FREQUENCY, 1.0)],
        lambda index, points: np.ones(len(points)),
    )
    rotation = np.asarray(_ROTATION)
    posed = PosedAperture(
        base, rotation, np.asarray(_POSE.position), _RECEIVER,
        np.asarray([_FREQUENCY]),
    )
    sample_rate, count = 8000.0, 9
    times = np.arange(count) / sample_rate

    def group_at(values):
        shape = values.shape
        flat = values.reshape(-1)
        x = 2.0 + 40.0 * flat
        points = np.column_stack((x, np.full_like(x, 0.3),
                                  np.full_like(x, 0.4)))
        return points.reshape(shape + (3,))

    def local_at(values):
        return (group_at(values) - _POSE.position) @ rotation

    receivers = group_at(times)
    local_receivers = local_at(times)
    expected = project_aperture_track(
        base, [_FREQUENCY], local_receivers, local_at, sample_rate)
    actual = posed.gain_track(
        [_FREQUENCY], receivers, group_at, sample_rate)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=1.0e-14)


@pytest.mark.parametrize("rotation", [
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, float("nan"))),
    3.0,
])
def test_illegal_group_rotations_are_rejected(rotation):
    element = replace(
        flat_plate_scene().elements[0], group_face_rotation=rotation)
    with pytest.raises(AssemblySpecError, match="group_face_rotation"):
        AssemblySpec((element,), ())


def test_preset_and_unknown_apertures_fail_at_the_compile_boundary():
    element = replace(
        flat_plate_scene().elements[0],
        group_face_rotation=_ROTATION,
        group_face_position=_POSE.position,
    )
    component = build_component(flat_plate_scene().elements[0])
    preset = replace(
        component, aperture=PresetAperture([_FREQUENCY], [1.0 + 0.0j]))
    with pytest.raises(ValueError, match="PresetAperture"):
        pose_component(element, preset)
    unknown = replace(component, aperture=object())
    with pytest.raises(ValueError, match="cannot project object"):
        pose_component(element, unknown)


def test_fallback_anchor_uses_the_translated_group_face_position():
    element = _posed(_element("frame3d"))
    component = build_component(element)
    component = replace(component, aperture=None)
    source = assembly_radiation_source(
        [component], {element.id: 0}, np.ones((component.M.shape[0], 1)),
        np.asarray([_FREQUENCY]), elements=[element],
    )
    assert source.anchors == (_POSE.position,)
