"""The kinematics layer: body→Jacobian-row mapping, the tool point, the servo lead, and the orientation tasks.

Everything here is checked against synthetic Jacobians rather than a simulator, which is the point: the arithmetic is
verifiable in milliseconds, and the one bug this module has had so far (an off-by-one in the row mapping) was a
pure-indexing mistake that a synthetic test catches immediately.

The damped-least-squares step itself — the tool and joint limits it obeys, the straight line a far target is walked
along, its posture term, and the two cases where a singular solve has to name the state it is in — is
`test_kinematics_step.py`'s.
"""

from __future__ import annotations

import math

import pytest
import torch

from hardware.kinematics import (
    ToolPoint,
    orientation_error,
    quat_to_matrix,
    resolve_jacobian_rows,
    servo_lead_factor,
    solve_position_step,
)

DTYPE = torch.float32


def _axis_angle(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    """Returns a ``(1, 3, 3)`` rotation matrix for a rotation about a unit axis."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [
            [
                [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
            ]
        ],
        dtype=DTYPE,
    )


def _quat_of(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    """Returns the ``(1, 4)`` ``(x, y, z, w)`` quaternion of a rotation about a unit axis."""
    half = angle / 2.0
    return torch.tensor([[axis[0] * math.sin(half), axis[1] * math.sin(half), axis[2] * math.sin(half), math.cos(half)]], dtype=DTYPE)


def _tool(*body_ids: int, num_base_dofs: int = 0) -> ToolPoint:
    return ToolPoint(
        name="test",
        body_ids=tuple(body_ids),
        jacobian_rows=resolve_jacobian_rows(body_ids, num_base_dofs),
    )


def _float64_rotation(axis: tuple[float, float, float], angle: float) -> "object":
    """Returns a ``(3, 3)`` float64 rotation about a unit axis.

    Not the module's own ``_axis_angle`` helper: that one is float32 like the rest of this file, and these tests are
    about the *arithmetic* of the log map, so a float32 input would cap the recoverable accuracy at ~1e-7 and make the
    tolerance meaningless.
    """
    import numpy as np

    vector = np.asarray(axis, dtype=float)
    vector = vector / np.linalg.norm(vector)
    x, y, z = vector
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def test_the_angular_velocity_of_a_known_rotation_is_recovered_exactly():
    """A finite difference of pose is exact here, so it must not be approximate: θ about u in dt is θ/dt along u.

    This is the instrument that answered why a grasped object rotates at all — the simulator's own velocity buffer for
    the object reads exactly zero on this path, so the rate has to come from the poses.
    """
    import numpy as np

    from hardware.kinematics import angular_velocity

    axis = np.array([1.0, 2.0, 3.0])
    angle = 0.21
    rotation = _float64_rotation(tuple(axis), angle)
    omega = angular_velocity(np.eye(3), rotation, 0.1)
    assert float(np.linalg.norm(omega)) == pytest.approx(angle / 0.1, rel=1e-7)
    assert np.allclose(omega / np.linalg.norm(omega), axis / np.linalg.norm(axis), atol=1e-7)

    identity = angular_velocity(rotation, rotation, 0.1)
    assert float(np.linalg.norm(identity)) == pytest.approx(0.0, abs=1e-12)


def test_the_rotation_vector_is_the_log_map_and_not_the_small_angle_shortcut():
    """At the angles a 30 Hz control rate actually produces, the shortcut is measurably low.

    ``vee(R - R')/2`` is exact to first order and **2% low at 23 deg** — a step size this scene reaches: the proxy
    cylinder gains 23 deg of tilt in a single control step when it tips out of a top grasp. The linearised form also
    reports a different axis as the angle grows, which is what would mis-attribute the cause it is being used to find.
    """
    import numpy as np

    from hardware.kinematics import rotation_vector

    axis = (0.0, 1.0, 0.0)
    for angle in (0.02, 0.1, 0.4):
        rotation = _float64_rotation(axis, angle)
        assert float(np.linalg.norm(rotation_vector(rotation))) == pytest.approx(angle, rel=1e-6)

    angle = 0.4
    rotation = _float64_rotation(axis, angle)
    shortcut = 0.5 * np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
    )
    # `|vee(R - R')/2| = sin(theta)` for a rotation of theta, so the 0.4 rad case is 2.6% low rather than 0.6% low.
    assert float(np.linalg.norm(shortcut)) == pytest.approx(math.sin(angle), rel=1e-9)
    assert float(np.linalg.norm(shortcut)) < 0.98 * float(np.linalg.norm(rotation_vector(rotation)))


def test_a_non_positive_interval_is_refused_rather_than_silently_flipping_the_rate():
    """A zero or negative dt turns a rate into a sign flip or a division by zero, and both are silent here."""
    import numpy as np

    from hardware.kinematics import angular_velocity

    with pytest.raises(ValueError, match="dt must be positive"):
        angular_velocity(np.eye(3), np.eye(3), 0.0)
    with pytest.raises(ValueError, match="dt must be positive"):
        angular_velocity(np.eye(3), np.eye(3), -0.1)


# ---------------------------------------------------------------------------- row mapping


def test_fixed_base_excludes_the_root_row():
    """A fixed-base articulation has no Jacobian row for its root, so every body shifts down by one.

    Regression: the offset is *not* ``num_base_dofs``. A fixed-base arm reports zero base DOFs and still needs the
    offset of one; getting it wrong reads one row past the end of the Jacobian, which on CUDA is a device-side
    assert rather than a Python exception.
    """
    assert resolve_jacobian_rows([0, 8, 9, 10], num_base_dofs=0) == (-1, 7, 8, 9)
    assert resolve_jacobian_rows([9, 10], num_base_dofs=0) == (8, 9)


def test_floating_base_keeps_the_root_row():
    assert resolve_jacobian_rows([0, 8, 9], num_base_dofs=6) == (0, 8, 9)


def test_finger_rows_fit_a_franka_sized_jacobian():
    """The Franka has 11 bodies and a fixed base, so the Jacobian has 10 body rows and rows 8/9 are the fingers."""
    num_bodies, num_jacobian_bodies = 11, 10
    rows = resolve_jacobian_rows([num_bodies - 2, num_bodies - 1], num_base_dofs=0)
    assert rows == (8, 9)
    assert max(rows) < num_jacobian_bodies


# ---------------------------------------------------------------------------- tool point


def test_tool_point_is_the_mean_of_its_bodies():
    poses = torch.zeros((1, 4, 7), dtype=DTYPE)
    poses[0, 1, :3] = torch.tensor([1.0, 0.0, 0.0])
    poses[0, 2, :3] = torch.tensor([0.0, 2.0, 0.0])
    tool = _tool(1, 2)
    torch.testing.assert_close(tool.position(poses)[0], torch.tensor([0.5, 1.0, 0.0]))


def test_tool_jacobian_selects_rows_and_joint_columns():
    """Rows come from the tool's bodies, columns from the commanded joints, and both are averaged."""
    jacobian = torch.zeros((1, 10, 6, 9), dtype=DTYPE)
    jacobian[0, 8, 0:3, :] = 2.0  # left finger linear block
    jacobian[0, 9, 0:3, :] = 4.0  # right finger linear block
    jacobian[0, 8, 3:6, :] = 99.0  # angular rows must be ignored
    tool = _tool(9, 10)

    linear = tool.linear_jacobian(jacobian, joint_ids=range(7))
    assert linear.shape == (1, 3, 7)
    torch.testing.assert_close(linear, torch.full((1, 3, 7), 3.0))

    subset = tool.linear_jacobian(jacobian, joint_ids=[0, 1])
    assert subset.shape == (1, 3, 2)


# ---------------------------------------------------------------------------- servo lead


def test_servo_lead_is_the_inverse_of_the_lag_it_compensates():
    """A PD joint servo tracks a ramp target with τ = kd/kp, so it realises only dt/τ of a commanded step.

    The lead is τ/dt; applying it must make the servo realise the *whole* delta in one control step. Checked at the
    numbers this stack actually runs: 400/80 at 30 Hz, where dt/τ = 1/6 and the measured realisation was 15-16 %.
    """
    stiffness = torch.full((1, 7), 400.0, dtype=DTYPE)
    damping = torch.full((1, 7), 80.0, dtype=DTYPE)
    lead = servo_lead_factor(stiffness, damping, 1.0 / 30.0)
    torch.testing.assert_close(lead, torch.full_like(lead, 6.0))

    # The realised fraction per step is dt/τ = 1/lead; leading the command by that factor restores it to one.
    realised_fraction = 1.0 / float(lead[0, 0])
    assert realised_fraction == pytest.approx(1.0 / 6.0)
    assert realised_fraction * float(lead[0, 0]) == pytest.approx(1.0)


def test_servo_lead_follows_the_gains_rather_than_a_constant():
    """Soft joints lag more, so they need a bigger lead; the factor is read from the plant, not hard-coded."""
    soft = servo_lead_factor(torch.full((1, 1), 80.0), torch.full((1, 1), 80.0), 1.0 / 30.0)
    stiff = servo_lead_factor(torch.full((1, 1), 400.0), torch.full((1, 1), 80.0), 1.0 / 30.0)
    assert float(soft[0, 0]) > float(stiff[0, 0])
    torch.testing.assert_close(soft, torch.full_like(soft, 20.0))  # clamped by max_lead, not the raw 30


def test_servo_lead_leaves_an_explicit_torque_joint_alone():
    """An explicit actuator has no position servo, so the lag model does not apply and the lead must be 1."""
    lead = servo_lead_factor(torch.zeros((1, 3), dtype=DTYPE), torch.full((1, 3), 80.0), 1.0 / 30.0)
    torch.testing.assert_close(lead, torch.ones_like(lead))


# ---------------------------------------------------------------------------- orientation task


def test_quat_to_matrix_is_scalar_last():
    """Regression guard for the convention that made every cup spawn upside down: the scalar is component 3."""
    identity = quat_to_matrix(torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE))
    torch.testing.assert_close(identity, torch.eye(3, dtype=DTYPE).expand(1, 3, 3))

    # 180 degrees about y: the top-down grasp orientation, hand z pointing at world -z.
    top_down = quat_to_matrix(torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=DTYPE))
    torch.testing.assert_close(top_down[0], torch.diag(torch.tensor([-1.0, 1.0, -1.0])))


def test_quat_to_matrix_matches_the_axis_angle_construction():
    for axis, angle in [((0.0, 0.0, 1.0), 0.7), ((0.0, 1.0, 0.0), 1.9), ((1.0, 0.0, 0.0), -0.4)]:
        torch.testing.assert_close(quat_to_matrix(_quat_of(axis, angle)), _axis_angle(axis, angle), atol=1e-6, rtol=1e-6)


def test_orientation_error_is_the_rotation_vector_from_current_to_desired():
    """``e`` must be the world rotation vector that takes the current orientation to the desired one.

    This is the contract the pose task rests on: the joint step solves ``J_angular · dq = e``, so a flipped or
    mis-scaled ``e`` drives the wrist *away* from the target instead of towards it. Verified about several axes and
    over a range where the linearisation is exact enough to matter.
    """
    for axis, angle in [((1.0, 0.0, 0.0), 0.3), ((0.0, 1.0, 0.0), -0.45), ((0.0, 0.0, 1.0), 0.6)]:
        error = orientation_error(torch.eye(3, dtype=DTYPE).expand(1, 3, 3), _axis_angle(axis, angle))
        torch.testing.assert_close(error[0], torch.tensor(axis, dtype=DTYPE) * angle, atol=1e-5, rtol=1e-5)


def test_orientation_error_is_zero_for_an_identical_orientation_and_adds_over_a_chain():
    rotation = _axis_angle((0.3, 0.5, 0.81), 0.9)
    torch.testing.assert_close(
        orientation_error(rotation, rotation), torch.zeros((1, 3), dtype=DTYPE), rtol=0.0, atol=1e-6
    )

    # A small increment applied on the left is recovered as the increment, whatever the starting orientation.
    increment = _axis_angle((0.0, 0.0, 1.0), 0.2)
    error = orientation_error(rotation, increment @ rotation)
    torch.testing.assert_close(error[0], torch.tensor([0.0, 0.0, 0.2], dtype=DTYPE), rtol=5e-3, atol=1e-3)


def test_a_pose_task_recovers_the_orientation_a_position_task_leaves_free():
    """With a redundant arm the stacked task solves both halves; the position-only task ignores the angular rows.

    Seven columns for six task rows, mirroring the real arm: with only three joints the 6x6 system is genuinely
    singular (the two blocks are both orthogonal, so ``J Jᵀ = [[I, Aᵀ], [A, I]]`` has a null space), and the solver
    says so.
    """
    jacobian = torch.zeros((1, 3, 7), dtype=DTYPE)
    jacobian[0, :, :3] = torch.eye(3, dtype=DTYPE)
    angular = torch.zeros((1, 3, 7), dtype=DTYPE)
    angular[0, :, 3:6] = torch.eye(3, dtype=DTYPE)
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.zeros((1, 3), dtype=DTYPE)  # position already correct
    rotation_error = torch.tensor([[0.0, 0.0, 0.4]], dtype=DTYPE)

    without = solve_position_step(
        current, jacobian, target, gain=1.0, damping=1e-6, max_joint_step=100.0, clip_error=100.0
    )
    torch.testing.assert_close(without, torch.zeros_like(without), rtol=0.0, atol=1e-6)

    with_orientation = solve_position_step(
        current,
        jacobian,
        target,
        gain=1.0,
        damping=1e-3,
        max_joint_step=100.0,
        clip_error=100.0,
        orientation_error=rotation_error,
        angular_jacobian=angular,
        clip_orientation_error=100.0,
    )
    assert float(with_orientation.norm()) > 0.3
    torch.testing.assert_close(
        angular @ with_orientation.unsqueeze(-1), rotation_error.unsqueeze(-1), rtol=1e-3, atol=1e-3
    )
    # The position half was already satisfied, so the step must not move the position joints.
    torch.testing.assert_close(with_orientation[0, :3], torch.zeros(3, dtype=DTYPE), rtol=0.0, atol=1e-3)


# ---------------------------------------------------------------------------- axis alignment


def test_axis_alignment_error_leaves_the_spin_about_the_axis_free():
    """The jaws are symmetric, so a hand yawed about its approach axis is an equally good grasp and must score zero.

    Regression: pinning the full orientation made that yaw a ~180° error, where the shortest-arc error is undefined
    and the task had no authority — measured, the tilt then sat at 380-1000 mrad with the wrist on a joint limit,
    while this tilt-only form reaches 0.0 mrad.
    """
    from hardware.kinematics import axis_alignment_error

    downward = torch.tensor([0.0, 0.0, -1.0], dtype=DTYPE)
    # The hand aligned with -z, then spun about its own approach axis by an arbitrary angle.
    base = _axis_angle((0.0, 1.0, 0.0), math.pi)
    for spin in (0.0, 0.5, math.pi - 1e-3, math.pi):
        spun = _axis_angle((0.0, 0.0, -1.0), spin) @ base
        error = axis_alignment_error(spun, downward, axis=2)
        assert float(error.norm()) < 1e-4, f"a {spin:.3f} rad spin must be free, got {float(error.norm()):.6f}"


def test_axis_alignment_error_points_the_short_way_and_measures_the_tilt():
    from hardware.kinematics import axis_alignment_error

    downward = torch.tensor([0.0, 0.0, -1.0], dtype=DTYPE)
    top_down = _axis_angle((0.0, 1.0, 0.0), math.pi)  # hand z already at world -z

    # Aligned already: nothing to do.
    torch.testing.assert_close(
        axis_alignment_error(top_down, downward, axis=2), torch.zeros((1, 3), dtype=DTYPE), rtol=0.0, atol=1e-6
    )

    # For a rotated pose, the contract is `desired = exp(e) @ current`: applying the error *as a rotation on the
    # left* must leave the axis aligned. Asserting the semantics rather than a hand-computed sign, because the sign
    # depends on which side the perturbation was applied to and that is exactly where a sign error hides. The tilt
    # axes are all perpendicular to the hand's z: a component *along* it is spin, which this form deliberately ignores
    # (measured, a 0.4 rad tilt about (0.6, 0, 0.8) reports 0.239 rad — the perpendicular part, 2·asin(sin(0.2)·0.6)).
    for tilt_axis, tilt_angle in [((1.0, 0.0, 0.0), 0.3), ((0.0, 1.0, 0.0), -0.5), ((0.6, 0.8, 0.0), 0.4)]:
        current = _axis_angle(tilt_axis, tilt_angle) @ top_down
        error = axis_alignment_error(current, downward, axis=2)
        magnitude = float(error.norm())
        assert magnitude == pytest.approx(abs(tilt_angle), rel=1e-3, abs=1e-4), "the error is the tilt angle"
        unit = error / error.norm().clamp(min=1e-9)
        restored = _axis_angle((float(unit[0, 0]), float(unit[0, 1]), float(unit[0, 2])), magnitude) @ current
        assert float(axis_alignment_error(restored, downward, axis=2).norm()) < 1e-4, "applying e must align the axis"

    # Antiparallel is the degenerate case: the axis is arbitrary, but the magnitude must still be pi.
    inverted = torch.eye(3, dtype=DTYPE).expand(1, 3, 3)  # hand z pointing *up*
    assert float(axis_alignment_error(inverted, downward, axis=2).norm()) == pytest.approx(math.pi, rel=1e-4)


