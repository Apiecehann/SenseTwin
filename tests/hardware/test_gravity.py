"""The gravity model a position servo does not have, and the command offset that stands in for one.

The pure half of :mod:`hardware.robots.gravity`: which bodies the first-moment sum runs over, which Jacobian column is
which joint, and the property the compensator exists for — that a servo resting ``tau_g / K`` below its command rests
*on* it once that offset is added. The plant's own numbers (0.0018 N·m between the model and the actuator torque it
predicts) are a runtime measurement and live in ``tools/diag_robot_plant.py``.

The regression worth keeping is the body/mass pairing. The Jacobian has one row fewer than the arm has bodies — the
fixed root has no row — so a sum written as ``sum(mass[i] * jac[i])`` pairs every mass with the wrong body and comes
out wrong by up to 0.84 N·m, which is half the load on ``panda_joint5``. It reads like an off-by-one and it is an
off-by-one, so it is pinned here rather than trusted.
"""

from __future__ import annotations

import pytest
import torch

from hardware.robots.gravity import (
    GRAVITY_LOAD_TOLERANCE,
    carries_its_own_weight,
    gravity_command_offset,
    gravity_joint_torque,
)

G = 9.81


def _jacobian(vertical: list[float], *, num_dofs: int | None = None) -> torch.Tensor:
    """Returns a ``(1, bodies, 6, dofs)`` Jacobian whose only filled row is vertical velocity."""
    bodies = len(vertical)
    dofs = bodies if num_dofs is None else num_dofs
    jac = torch.zeros((1, bodies, 6, dofs), dtype=torch.float32)
    for body, value in enumerate(vertical):
        jac[0, body, 2, 0] = value
    return jac


def test_a_link_held_out_sideways_loads_the_shoulder_by_its_weight_times_its_reach():
    """The one case that can be checked by hand: a point mass at radius ``r`` needs ``m g r`` to hold."""
    mass = torch.tensor([[1.0, 5.0, 2.0]], dtype=torch.float32)  # a root body, then the two Jacobian bodies
    # Body 1's COM sits 0.3 m along +x, and a positive joint-0 rotation about +y sends it *down*, so d z / d q = -0.3.
    jac = _jacobian([0.0, -0.3])
    torque = gravity_joint_torque(jac, mass, [0], gravity=G)
    assert float(torque[0, 0]) == pytest.approx(-2.0 * G * 0.3, rel=1e-6)


def test_zero_gravity_is_no_load():
    mass = torch.tensor([[1.0, 5.0, 2.0]], dtype=torch.float32)
    torque = gravity_joint_torque(_jacobian([0.0, -0.3]), mass, [0], gravity=0.0)
    assert float(torque.abs().max()) == 0.0


def test_the_mass_paired_with_a_row_is_the_body_that_row_belongs_to():
    """Row 0 is body 1 on a fixed base, so the root body's own mass is never in the sum."""
    mass = torch.tensor([[100.0, 1.0, 2.0]], dtype=torch.float32)
    torque = gravity_joint_torque(_jacobian([1.0, 1.0]), mass, [0], gravity=G, body_offset=1)
    assert float(torque[0, 0]) == pytest.approx(G * (1.0 + 2.0), rel=1e-6)
    floating = gravity_joint_torque(_jacobian([1.0, 1.0]), mass, [0], gravity=G, body_offset=0)
    assert float(floating[0, 0]) == pytest.approx(G * (100.0 + 1.0), rel=1e-6)


def test_the_columns_come_back_in_the_order_they_were_asked_for():
    mass = torch.tensor([[0.0, 3.0]], dtype=torch.float32)
    jac = torch.zeros((1, 1, 6, 3), dtype=torch.float32)
    jac[0, 0, 2, :] = torch.tensor([1.0, 2.0, 3.0])
    torque = gravity_joint_torque(jac, mass, [2, 0], gravity=G)
    assert [float(v) for v in torque[0]] == pytest.approx([3.0 * 3.0 * G, 3.0 * 1.0 * G])


def test_a_jacobian_and_a_mass_vector_that_disagree_are_refused():
    """Silently summing what happens to line up is how one joint's load is divided by another joint's gain."""
    mass = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="do not describe the same arm"):
        gravity_joint_torque(_jacobian([1.0, 1.0]), mass, [0], gravity=G)


def test_the_offset_divides_each_joint_by_its_own_stiffness():
    mass = torch.tensor([[1.0, 4.0]], dtype=torch.float32)
    jac = torch.zeros((1, 1, 6, 2), dtype=torch.float32)
    jac[0, 0, 2, :] = torch.tensor([1.0, 1.0])
    stiffness = torch.tensor([[80.0, 400.0, 1.0]], dtype=torch.float32)
    offset = gravity_command_offset(jac, mass, stiffness, [0, 1], gravity=G)
    assert [float(v) for v in offset[0]] == pytest.approx([4.0 * G / 80.0, 4.0 * G / 400.0])


def test_the_offset_puts_a_spring_servo_back_on_the_pose_it_was_commanded():
    """The whole point: ``q = q_cmd - tau_g / K``, so commanding ``q_target + tau_g / K`` gives ``q == q_target``."""
    mass = torch.tensor([[1.0, 4.0, 1.5]], dtype=torch.float32)
    jac = _jacobian([-0.25, -0.40])
    stiffness = torch.tensor([[80.0, 400.0]], dtype=torch.float32)
    torque = gravity_joint_torque(jac, mass, [0, 1], gravity=G)
    offset = gravity_command_offset(jac, mass, stiffness, [0, 1], gravity=G)

    target = torch.tensor([[0.5, -0.3]], dtype=torch.float32)
    rested = (target + offset) - torque / stiffness  # what a position servo does with that command
    assert torch.allclose(rested, target, atol=1e-6)


def test_an_arm_that_holds_its_command_is_not_carrying_a_weight():
    """The gate, against the three offsets this plant actually produces."""
    commanded = torch.zeros((1, 7), dtype=torch.float32)
    weightless = commanded.clone()
    assert not carries_its_own_weight(commanded, weightless)

    stiff = commanded.clone()
    stiff[0, 3] = -0.0518  # measured: the scripted gains under the arm's own weight
    assert carries_its_own_weight(commanded, stiff)

    physical = commanded.clone()
    physical[0, 3] = -0.2205  # measured: upstream's gains, 152 mm at the tool
    assert carries_its_own_weight(commanded, physical)

    at_tolerance = commanded.clone()
    at_tolerance[0, 0] = -GRAVITY_LOAD_TOLERANCE
    assert not carries_its_own_weight(commanded, at_tolerance), "the tolerance is the boundary, not a value above it"
