"""A physical receiver retains freely falling fluid without scripted clamping."""

import numpy as np
import pytest
import warp as wp
from deps.audio_liquid import LiquidContents


@pytest.mark.slow
def test_receiver_floor_retains_a_falling_liquid_column():
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("implicit MPM regression requires CUDA")
    np.random.seed(1043)
    pose = np.array([0.45, -0.17, 0.045, 0, 0, 0, 1], dtype=np.float32)
    fluid = LiquidContents("pour", pose, "cuda:0")
    # Initial-condition perturbation only: release the same fluid column
    # 200 mm above the receiver, away from the source cup.
    points = fluid.state.particle_q.numpy() + np.array(
        [0.05, 0.27, 0.2], dtype=np.float32
    )
    fluid.state.particle_q.assign(points)
    for _ in range(35):
        points, velocity = fluid.advance(pose, np.zeros(6, dtype=np.float32))
    assert np.isfinite(points).all() and np.isfinite(velocity).all()
    assert np.mean(points[:, 2] > 0.006) > 0.95
    assert np.quantile(points[:, 2], 0.9) < 0.025


@pytest.mark.slow
def test_funnel_drains_an_off_centre_column_into_the_receiver():
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("implicit MPM regression requires CUDA")
    np.random.seed(1043)
    pose = np.array([0.45, -0.17, 0.045, 0, 0, 0, 1], dtype=np.float32)
    fluid = LiquidContents("fill", pose, "cuda:0")
    # Released above the inclined floor, rather than directly over its hole.
    points = fluid.state.particle_q.numpy() + np.array(
        [0.05, 0.32, 0.27], dtype=np.float32
    )
    fluid.state.particle_q.assign(points)
    for _ in range(90):
        points, velocity = fluid.advance(pose, np.zeros(6, dtype=np.float32))
    assert np.isfinite(points).all() and np.isfinite(velocity).all()
    inside = (np.abs(points[:, :2] - [0.5, 0.1]) < 0.085).all(axis=1)
    inside &= (points[:, 2] > 0.004) & (points[:, 2] < 0.09)
    assert inside.mean() > 0.3
