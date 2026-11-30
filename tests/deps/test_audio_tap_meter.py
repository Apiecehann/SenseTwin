"""Geometry and substep signal checks for the supported tap meter."""

import numpy as np
import pytest
import warp as wp

from tasks.audio_physical.tap_geometry import (
    BOARD_DENSITY, BOARD_SIZE, STRIKER_DENSITY, board_mesh,
    mass_properties, striker_mesh,
)
from deps.newton_audio_tap import accumulate, clear_interval, manager_class


def test_meter_wraps_the_concrete_mjwarp_solver():
    assert "NewtonMJWarpManager" in {base.__name__ for base in manager_class().__mro__}


@pytest.mark.parametrize("builder,density,volume", [
    (striker_mesh, STRIKER_DENSITY, np.pi * 0.025**2 * 0.06),
    (board_mesh, BOARD_DENSITY, np.prod(BOARD_SIZE)),
])
def test_bevelled_mesh_has_physical_mass_and_outward_faces(builder, density, volume):
    points, faces = builder()
    mass, centre, inertia = mass_properties(points, faces, density)
    # Bevels remove a small amount from the analytic cylinder/cuboid.
    assert 0.98 * density * volume < mass < density * volume
    np.testing.assert_allclose(centre, 0, atol=1e-12)
    assert np.linalg.eigvalsh(inertia).min() > 0
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(np.sum(normals * triangles.mean(axis=1), axis=1) > 0)


def test_short_contact_is_kept_until_the_control_sample():
    load = wp.array([3.0], dtype=float, device="cpu")
    speed = wp.array([0.1], dtype=float, device="cpu")
    armed = wp.array([1], dtype=int, device="cpu")
    stats = wp.zeros(6, device="cpu")
    for force in (3.0, 5.0, 0.0):
        load.assign(np.array([force], dtype=np.float32))
        wp.launch(accumulate, dim=1, inputs=[load, speed, armed, 0.001, stats], device="cpu")
    np.testing.assert_allclose(stats.numpy(), [0.008, 5, 0.002, 0.1, 0.008, 1], rtol=1e-5)
    wp.launch(clear_interval, dim=3, inputs=[stats], device="cpu")
    np.testing.assert_allclose(stats.numpy(), [0, 0, 0, 0.1, 0.008, 1], rtol=1e-5)


@pytest.mark.parametrize("force,velocity,ready", [(0.0, 0.1, 1), (3.0, 0.0, 1), (3.0, 0.1, 0)])
def test_air_resting_and_unrearmed_contact_do_not_count(force, velocity, ready):
    stats = wp.zeros(6, device="cpu")
    wp.launch(accumulate, dim=1, inputs=[
        wp.array([force], dtype=float, device="cpu"),
        wp.array([velocity], dtype=float, device="cpu"),
        wp.array([ready], dtype=int, device="cpu"), 0.001, stats,
    ], device="cpu")
    assert stats.numpy()[5] == 0
