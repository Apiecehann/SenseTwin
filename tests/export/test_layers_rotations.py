"""Layer 1, rotations: the quaternion conventions and the log and exp maps a coded orientation travels through.

Measured against a hand-written Rodrigues matrix and against float64 round trips rather than against the module's own
inverse, because a rotation wrong by a transpose or a factor of two still writes a file of the right shape."""

from __future__ import annotations

import math

import numpy as np
import pytest

from export.rotations import (
    quat_multiply,
    quat_to_matrix,
    rotation_vector,
    rotation_vector_to_quat,
)

from _layers_scene import _axis_angle_matrix, _unit


# ---------------------------------------------------------------------------- rotations


@pytest.mark.parametrize(
    ("axis", "angle"),
    [((0.0, 0.0, 1.0), 0.7), ((1.0, 2.0, -0.5), 2.1), ((0.0, 1.0, 0.0), -0.4), ((0.3, -0.5, 0.81), math.pi - 1e-3)],
)
def test_quat_to_matrix_matches_a_hand_built_rotation_for_a_known_axis_angle(axis, angle):
    """The ``(x, y, z, w)``, scalar-last convention is the one place a rotation silently transposes or negates.

    The hand-written matrix is the reference, not the module's own inverse: a test that converted the quaternion with
    the same convention it is checking would agree with a transposed matrix as happily as with the right one.
    """
    direction = _unit(axis)
    half = angle / 2.0
    quat = np.append(direction * math.sin(half), math.cos(half))
    assert np.allclose(quat_to_matrix(quat), _axis_angle_matrix(axis, angle), atol=1e-12)


def test_quat_multiply_composes_two_rotations_the_way_their_matrices_compose():
    """Composing quaternions is how a relative orientation is decoded, so it has to be the matrix product."""
    first = rotation_vector_to_quat(_unit((1.0, -0.5, 2.0)) * 0.9)
    second = rotation_vector_to_quat(_unit((0.2, 0.7, -0.3)) * 1.7)
    composed = quat_multiply(first, second)
    assert np.allclose(quat_to_matrix(composed), quat_to_matrix(first) @ quat_to_matrix(second), atol=1e-12)
    assert np.allclose(np.linalg.norm(composed), 1.0, atol=1e-15)
    # Matched at 0.9 rad and 1.7 rad about unaligned axes, so the product is not accidentally commutative here.
    assert not np.allclose(quat_multiply(second, first), composed, atol=1e-3)


def test_a_quaternion_and_its_negation_give_the_same_rotation_vector():
    """``q`` and ``-q`` are one orientation, so every rotation comparison has to be sign-blind or it reports 2*pi."""
    quat = rotation_vector_to_quat(_unit((1.0, -0.75, 0.2)) * 1.2)
    positive = rotation_vector(quat_to_matrix(quat))
    negative = rotation_vector(quat_to_matrix(-quat))
    assert np.array_equal(positive, negative)
    assert float(np.linalg.norm(positive)) > 0.0


@pytest.mark.parametrize("offset", [0.0, 1e-12, 1e-9])
def test_a_rotation_near_pi_returns_a_vector_of_length_pi(offset):
    """At pi the skew part of the matrix vanishes, so the axis has to be read from ``R + I`` or the length collapses.

    Without that branch the length at exactly pi is zero - ``skew`` is zero and the general formula has nothing left
    to read - so this is the degenerate case the branch exists for, and the offsets are chosen small enough that the
    assertion does not depend on where the branch boundary is drawn. The sign of the axis is genuinely ambiguous at
    pi - both ``u`` and ``-u`` describe the same rotation - so the axis is checked up to sign.
    """
    direction = _unit((0.3, -0.5, 0.81))
    recovered = rotation_vector(quat_to_matrix(rotation_vector_to_quat(direction * (math.pi - offset))))
    assert float(np.linalg.norm(recovered)) == pytest.approx(math.pi, abs=1e-9)
    assert abs(float(np.dot(recovered / np.linalg.norm(recovered), direction))) == pytest.approx(1.0, abs=1e-9)


def test_the_log_map_is_exact_at_the_angles_a_control_step_produces():
    """A dataset's coded orientation is this number, and its per-step rotations are ~1e-3 rad.

    Measured, the error is 1.1e-22 rad at 1e-6, 5.4e-20 at 1e-3 and 7e-18 at 0.05 - full float64, which is what lets
    the End-Effector round trip below be asserted against the float32 spacing rather than against a loose tolerance. A
    form that lost the angle to ``acos`` of a rounded trace would return exactly zero at these sizes, because
    ``cos(1e-8)`` rounds to 1.0 in float64.
    """
    direction = _unit((0.3, -0.5, 0.81))
    for angle in (1e-12, 1e-9, 1e-6, 1e-3, 0.05):
        recovered = rotation_vector(quat_to_matrix(rotation_vector_to_quat(direction * angle)))
        assert np.allclose(recovered, direction * angle, rtol=1e-12, atol=0.0), f"angle {angle}"


def test_quat_to_matrix_followed_by_rotation_vector_recovers_the_axis_angle_to_a_nanoradian():
    """``log(exp(v)) == v`` for ``|v| < pi`` is the contract the module docstring states, to float64.

    A regression guard rather than a formality: this layer once returned ``2 * theta * u`` here, which coded every
    End-Effector orientation at twice its angle and left 0.1-0.27 rad of rotation residual in the relative and delta
    round trips. Measured on the current source, the worst error over this spread is 2.2e-14 rad at 2.1 rad, so the
    1e-9 asserted below is seven orders of magnitude of headroom around a real value.
    """
    direction = _unit((0.3, -0.5, 0.81))
    for angle in (1e-3, 0.05, 0.7, 2.1, math.pi - 2e-3):
        recovered = rotation_vector(quat_to_matrix(rotation_vector_to_quat(direction * angle)))
        assert np.allclose(recovered, direction * angle, atol=1e-9), f"angle {angle}: got {recovered}"


def test_a_rotation_vector_round_trips_through_a_quaternion_up_to_pi_minus_one_milliradian():
    """The round trip a dataset depends on: code an orientation, put it in a file, decode it back.

    Measured over 24 geometrically spaced angles in ``[1e-9, pi - 1e-3]``: the worst component error is 9.404e-14 rad,
    at the largest sample, where the trace-based cosine is least well conditioned. The sampled range stops 1e-3 short
    of pi, outside the degenerate band of the last ~1e-6 rad where the axis has to come from ``R + I`` and the length
    is returned as exactly pi (pinned by :func:`test_a_rotation_near_pi_returns_a_vector_of_length_pi`), so the whole
    range is asserted at 1e-9 rather than carving a band out of it.
    """
    direction = _unit((0.3, -0.5, 0.81))
    worst = 0.0
    for angle in np.geomspace(1e-9, math.pi - 1e-3, 24):
        recovered = rotation_vector(quat_to_matrix(rotation_vector_to_quat(direction * angle)))
        worst = max(worst, float(np.abs(recovered - direction * angle).max()))
    assert worst <= 1e-9, f"worst round-trip error {worst:.3e} rad"
