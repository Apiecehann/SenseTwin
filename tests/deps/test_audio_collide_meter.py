"""Independent short-contact and continuous-pushing controls for tasks §20."""

import numpy as np
import pytest
import warp as wp

from deps.newton_audio_collide import accumulate
from deps.newton_audio_tap import clear_interval


def run_contact(steps, receiver_speed=0.0, approach=0.5):
    pair, robot_a, robot_b = (wp.zeros(1, device="cpu") for _ in range(3))
    velocity = wp.array([approach, receiver_speed], dtype=float, device="cpu")
    history, stats = wp.zeros(3, device="cpu"), wp.zeros(9, device="cpu")
    for f, a, b in steps:
        for array, value in ((pair, f), (robot_a, a), (robot_b, b)):
            array.assign(np.array([value], dtype=np.float32))
        wp.launch(accumulate, dim=1, inputs=[pair, robot_a, robot_b, velocity, history, 0.005, stats], device="cpu")
    return stats


def test_substep_impact_survives_until_control_sample():
    stats = run_contact([(0, 2, 0), (0, 0, 0), (0, 0, 0), (8, 0, 0), (2, 0, 0), (0, 0, 0)])
    np.testing.assert_allclose(stats.numpy(), [0.05, 8, 0.01, 0.5, 0.05, 1, 0.01, 0, 0], rtol=1e-5)
    wp.launch(clear_interval, dim=3, inputs=[stats], device="cpu")
    np.testing.assert_allclose(stats.numpy()[:3], 0)
    assert stats.numpy()[5] == 1


@pytest.mark.parametrize("steps,receiver_speed,approach", [
    ([(0, 2, 0), (8, 2, 0), (2, 0, 0), (2, 0, 0), (2, 0, 0)], 0, 0.5),
    ([(0, 0, 0), (0, 0, 0), (8, 0, 0)], 0, 0.5),
    ([(0, 2, 0), (0, 0, 0), (8, 0, 0)], 0, 0.5),
    ([(0, 2, 0), (0, 0, 0), (0, 0, 0), (8, 0, 1)], 0, 0.5),
    ([(0, 2, 0), (0, 0, 0), (0, 0, 0), (8, 0, 0)], 0.1, 0.5),
    ([(0, 2, 0), (0, 0, 0), (0, 0, 0), (8, 0, 0)], 0, 0.0),
])
def test_pushed_unlaunched_premature_or_already_moving_contacts_fail(steps, receiver_speed, approach):
    assert run_contact(steps, receiver_speed, approach).numpy()[5] == 0
