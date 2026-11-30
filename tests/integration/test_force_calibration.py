"""Known-mass contact resultant under two gravity directions, then release/reset."""
import numpy as np
import pytest
import warp as wp
import newton
from newton.sensors import SensorContact
from newton.solvers import SolverMuJoCo

pytestmark = pytest.mark.slow
MASS_KG = 1.0
GRAVITY = 9.81
RELATIVE_TOLERANCE = .03  # Declared before calibration.
ZERO_TOLERANCE_N = 1e-5


@pytest.mark.parametrize("axis", [0, 2])
def test_static_resultant_direction_no_contact_and_release(axis):
    gravity = np.zeros(3)
    gravity[axis] = -GRAVITY
    builder = newton.ModelBuilder(up_axis=axis, gravity=tuple(gravity))
    builder.default_shape_cfg.density = 1000.0
    builder.add_ground_plane()
    position = np.zeros(3)
    position[axis] = .30
    body = builder.add_body(xform=wp.transform(tuple(position), wp.quat_identity()), label="calibration")
    builder.add_shape_box(body, hx=.05, hy=.05, hz=.05)
    model = builder.finalize(device="cuda:0")
    np.testing.assert_allclose(model.body_mass.numpy()[body], MASS_KG, atol=1e-6)
    solver = SolverMuJoCo(model, njmax=200)
    sensor = SensorContact(model, sensing_bodies=["calibration"])
    contacts = newton.Contacts(solver.get_max_contact_count(), 0, device=model.device,
                              requested_attributes=model.get_requested_contact_attributes())
    state, out, control = model.state(), model.state(), model.control()

    def step(state, out):
        solver.step(state, out, control, None, 1 / 240)
        solver.update_contacts(contacts, out)
        sensor.update(out, contacts)
        return out, state, sensor.total_force.numpy()[0].copy()

    state, out, initial = step(state, out)
    np.testing.assert_allclose(initial, 0, atol=ZERO_TOLERANCE_N)
    forces = []
    for index in range(480):
        state, out, force = step(state, out)
        if index >= 460:
            forces.append(force)
    measured = np.mean(forces, axis=0)
    expected = -gravity * MASS_KG
    error = float(np.linalg.norm(measured - expected))
    print(f"axis={axis},expected_N={expected.tolist()},measured_N={measured.tolist()},error_N={error}")
    assert error < MASS_KG * GRAVITY * RELATIVE_TOLERANCE
    # Reset the body into its original airborne pose; old contacts must disappear.
    state, out = model.state(), model.state()
    state, out, released = step(state, out)
    np.testing.assert_allclose(released, 0, atol=ZERO_TOLERANCE_N)
