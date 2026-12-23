"""Component modal projection and traction virtual work."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.model import (
    ComponentModel,
    VectorPortMap,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import PortSpec
from sensetwin.sensors.audio.pbr_engine.physics.graph.traction import (
    TractionError,
    assembly_traction_map,
    modal_traction_map,
    rigid_tangent_columns,
    rotate_traction_map,
    traction_channels,
    traction_modal_drive,
)


def _component(name, normal, tangent_x, tangent_y):
    normal = np.asarray(normal, dtype=float)
    columns = np.column_stack((normal, tangent_x, tangent_y))
    mapping = VectorPortMap(columns, np.eye(3))
    return ComponentModel(
        element_id=name, kind="solid", M=np.eye(2), K=np.diag([4.0, 9.0]),
        damping_eta=np.full(2, 1.0e-4), port_maps={name: normal[:, None]},
        radiation_resistance=np.zeros(2), labels=("a", "b"), material=None,
        total_mass_kg=1.0, vector_port_maps={name: mapping},
    )


def _parts():
    first = _component("a", [1.0, 0.0], [0.0, 1.0], [0.5, 0.0])
    second = _component("b", [0.0, 1.0], [1.0, 0.0], [0.0, 0.5])
    return first, second


def test_modal_projection_uses_assembled_vectors_and_is_reciprocal():
    first, second = _parts()
    matrix = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3],
                       [0.3, 0.0, 1.0], [0.1, 0.4, 1.0]])
    vectors = np.linalg.qr(matrix)[0]
    a = modal_traction_map(first, vectors, "a", offset=0)
    b = modal_traction_map(second, vectors, "b", offset=2)
    np.testing.assert_allclose(a, vectors[:2].T @ first.vector_port_maps[
        "a"].columns)
    cross = a @ b.T
    force_a, force_b = np.array([1.0, 2.0, -1.0]), np.array([-0.5, 1.0, 3.0])
    assert force_a @ cross @ force_b == pytest.approx(
        force_b @ cross.T @ force_a)


def test_static_identity_preserves_generalized_force_and_port_pickup():
    first, _ = _parts()
    mapping = modal_traction_map(first, np.eye(2), "a")
    force = np.array([2.0, -3.0, 4.0])
    coordinates = np.array([0.5, -0.25])
    np.testing.assert_allclose(mapping, first.vector_port_maps["a"].columns)
    np.testing.assert_allclose(traction_modal_drive(mapping, force),
                               first.vector_port_maps["a"].columns @ force)
    pickup = mapping.T @ coordinates
    np.testing.assert_allclose(pickup,
                               first.vector_port_maps["a"].columns.T
                               @ coordinates)
    assert force @ pickup == pytest.approx(
        traction_modal_drive(mapping, force) @ coordinates)


def test_missing_or_invalid_tangential_channels_are_rejected():
    first, _ = _parts()
    with pytest.raises(TractionError, match="no tangential"):
        assembly_traction_map(type("C", (), {"port_vectors": {}})(), "a.p")
    with pytest.raises(TractionError, match="explicit 3D frame"):
        traction_channels(first, "a", [[0.0], [1.0]], [[1.0], [0.0]])
    with pytest.raises(ValueError, match="tangential DOFs"):
        VectorPortMap(np.column_stack(([1.0, 0.0], [0.0, 0.0],
                                       [1.0, 0.0])), np.eye(3))
    with pytest.raises(ValueError, match="orthonormal"):
        VectorPortMap(np.ones((2, 3)), np.ones((3, 3)))
    port = PortSpec("p", "point", position=(0.0, 0.0, 0.1),
                    normal=(1.0, 0.0, 1.0), direction=(0.0, 1.0, 0.0))
    with pytest.raises(TractionError, match="axis-aligned"):
        rigid_tangent_columns(port, (1.0, 1.0, 0.1), (1.0, 1.0))


def test_rotation_preserves_virtual_work_in_the_contact_frame():
    first, _ = _parts()
    mapping = modal_traction_map(first, np.eye(2), "a")
    angle = 0.37
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    rotated = rotate_traction_map(mapping, rotation)
    force = np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(
        traction_modal_drive(rotated, force),
        traction_modal_drive(mapping, rotation.T @ force))
