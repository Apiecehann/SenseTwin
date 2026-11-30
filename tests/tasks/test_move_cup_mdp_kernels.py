"""Warp kernel parity for the move-cup MDP, on synthetic data (no simulator, no assets).

Two kinds of check, following upstream's own guidance for migrated warp terms:

* **implementation parity** — the kernel's output equals an independent numpy computation of the same quantity;
* **capture parity** — running the kernel inside ``wp.ScopedCapture()`` and replaying the graph produces the same
  values as the eager run. A mismatch means capture-unsafe code (stale pointers, allocation, lazy properties).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("warp")
import warp as wp  # noqa: E402

from tasks.spec import SuccessSpec  # noqa: E402
from tasks.interfaces import TaskState  # noqa: E402
from tasks.mdp import observations as obs  # noqa: E402
from tasks.mdp import terminations as term  # noqa: E402
from tasks.move_cup.assets import CUP_BASE_XY, CUP_COLORS, CUP_HEIGHT, TABLE_HEIGHT  # noqa: E402
from tasks.move_cup.success import move_cup_success  # noqa: E402

DEVICE = "cuda:0" if wp.get_cuda_devices() else "cpu"

IDENTITY7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _poses(rows: list[tuple[float, float, float]]) -> np.ndarray:
    """Builds an ``(n, 7)`` pose array with identity orientations."""
    out = np.tile(IDENTITY7, (len(rows), 1))
    for index, (x, y, z) in enumerate(rows):
        out[index, :3] = (x, y, z)
    return out


def _cup_pose_arrays(rows: list[tuple[float, float, float]]) -> list[wp.array]:
    """Builds one ``(1, 1, 7)`` pose array per cup slot.

    The task uses three separate ``RigidObject`` assets, so each cup's binding carries a trailing link dimension of
    one — the tests mirror that shape rather than a single collection array.
    """
    return [
        wp.array(_poses([row])[None, ...], dtype=wp.transformf, device=DEVICE)
        for row in rows
    ]


def _cup_vel_arrays(speeds: list[tuple[float, float, float]]) -> list[wp.array]:
    """Builds one ``(1, 1, 6)`` spatial-velocity array per cup slot."""
    arrays = []
    for speed in speeds:
        vel = np.zeros((1, 1, 6), dtype=np.float32)
        vel[0, 0, :3] = speed
        arrays.append(wp.array(vel, dtype=wp.spatial_vectorf, device=DEVICE))
    return arrays


def _quat_rotate_inverse(quat: tuple[float, float, float, float], vec: np.ndarray) -> np.ndarray:
    """Rotates *vec* by the inverse of a unit quaternion ``(x, y, z, w)``.

    This is the independent reference the kernel is checked against, so the rotation matrix is written out in the
    standard convention (``R``) and the inverse is its transpose.
    """
    x, y, z, w = quat
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rotation.T @ vec


def test_cup_pos_in_base_matches_numpy_for_a_rotated_base():
    """The base frame transform is the inverse of the robot pose, not a translation."""
    # 90 degrees about +z, expressed as (x, y, z, w)
    base_quat = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    base_pose = np.array([[0.30, -0.10, 0.20, *base_quat]], dtype=np.float32)
    cup_rows = [(0.35, 0.00, 0.045), (0.60, 0.12, 0.045), (0.40, -0.25, 0.045)]
    slot = np.array([2], dtype=np.int32)

    base_wp = wp.array(base_pose, dtype=wp.transformf, device=DEVICE)
    cup_wp = _cup_pose_arrays(cup_rows)
    slot_wp = wp.array(slot, dtype=wp.int32, device=DEVICE)
    out = wp.zeros((1, 3), dtype=wp.float32, device=DEVICE)

    wp.launch(kernel=obs._object_pos_in_base_kernel, dim=1, inputs=[base_wp, *cup_wp, slot_wp, out], device=DEVICE)
    wp.synchronize()

    expected = _quat_rotate_inverse(base_quat, np.array(cup_rows[2], dtype=np.float32) - base_pose[0, :3])
    np.testing.assert_allclose(out.numpy()[0], expected, atol=1e-5)


def test_cup_slot_selection_picks_the_requested_cup():
    """Each slot resolves to its own asset binding, not to the first one."""
    base_pose = np.array([[0.0, 0.0, 0.0, *IDENTITY7[3:]]], dtype=np.float32)
    cup_rows = [(0.11, 0.0, 0.0), (0.22, 0.0, 0.0), (0.33, 0.0, 0.0)]
    base_wp = wp.array(base_pose, dtype=wp.transformf, device=DEVICE)
    cup_wp = _cup_pose_arrays(cup_rows)

    for slot_index, expected_x in enumerate((0.11, 0.22, 0.33)):
        out = wp.zeros((1, 3), dtype=wp.float32, device=DEVICE)
        slot_wp = wp.array(np.array([slot_index], dtype=np.int32), dtype=wp.int32, device=DEVICE)
        wp.launch(kernel=obs._object_pos_in_base_kernel, dim=1, inputs=[base_wp, *cup_wp, slot_wp, out], device=DEVICE)
        wp.synchronize()
        np.testing.assert_allclose(out.numpy()[0, 0], expected_x, atol=1e-6)


def test_gripper_open_ratio_matches_the_pure_formula():
    joint_pos = np.array([[0.04, 0.04], [0.00, 0.00], [0.02, 0.00], [0.05, -0.01]], dtype=np.float32)
    finger_ids = np.array([0, 1], dtype=np.int32)
    out = wp.zeros((4, 1), dtype=wp.float32, device=DEVICE)

    wp.launch(
        kernel=obs._gripper_open_ratio_kernel,
        dim=4,
        inputs=[
            wp.array(joint_pos, dtype=wp.float32, device=DEVICE),
            wp.array(finger_ids, dtype=wp.int32, device=DEVICE),
            0.0,
            0.04,
            out,
        ],
        device=DEVICE,
    )
    wp.synchronize()

    # mean of the per-finger ratio, each clipped to [0, 1]
    expected = [1.0, 0.0, 0.25, 0.5]
    np.testing.assert_allclose(out.numpy()[:, 0], expected, atol=1e-6)


def _success_scene(target_pos: tuple[float, float, float], gripper_q: float = 0.04, speed: float = 0.0):
    """Builds device state for the success kernel: yellow at slot 0, green at 1, blue (target) at 2."""
    cup_rows = [
        (CUP_BASE_XY["yellow"][0], CUP_BASE_XY["yellow"][1], TABLE_HEIGHT + 0.5 * CUP_HEIGHT),
        (CUP_BASE_XY["green"][0], CUP_BASE_XY["green"][1], TABLE_HEIGHT + 0.5 * CUP_HEIGHT),
        target_pos,
    ]
    joint_pos = np.array([[gripper_q, gripper_q]], dtype=np.float32)
    return {
        "cup_pose": _cup_pose_arrays(cup_rows),
        "cup_vel": _cup_vel_arrays([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, speed, 0.0)]),
        "joint_pos": wp.array(joint_pos, dtype=wp.float32, device=DEVICE),
        "finger_ids": wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        "target_slot": wp.array(np.array([2], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        "reference_slot": wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        "side_sign": wp.array(np.array([1.0], dtype=np.float32), dtype=wp.float32, device=DEVICE),
    }


def _run_success(state, *, hold_steps: int, steps: int, capture: bool = False):
    """Runs the success kernel for *steps* steps, e.g. eagerly or through a captured graph."""
    hold = wp.zeros((1,), dtype=wp.int32, device=DEVICE)
    first = wp.full((1,), -1, dtype=wp.int32, device=DEVICE)
    count = wp.zeros((1,), dtype=wp.int32, device=DEVICE)
    done = wp.zeros((1,), dtype=wp.bool, device=DEVICE)

    inputs = [
        *state["cup_pose"],
        *state["cup_vel"],
        state["joint_pos"],
        state["finger_ids"],
        state["target_slot"],
        state["reference_slot"],
        state["side_sign"],
        0.0,
        0.04,
        0.030,
        0.010,
        0.95,
        0.050,
        0.90,
        0.05,
        hold_steps,
        hold,
        first,
        count,
        done,
    ]

    def launch():
        wp.launch(kernel=term._task_success_kernel, dim=1, inputs=inputs, device=DEVICE)

    if capture:
        # Warm-up launch (required before capture), then discard its effect so the replayed steps start from the
        # same state as the eager run — otherwise this compares 6 steps against 7.
        launch()
        with wp.ScopedCapture(device=DEVICE) as captured:
            launch()
        hold.zero_()
        count.zero_()
        first.fill_(-1)
        done.zero_()
        for _ in range(steps):
            wp.capture_launch(captured.graph)
    else:
        for _ in range(steps):
            launch()
    wp.synchronize()
    return done.numpy().copy(), first.numpy().copy(), count.numpy().copy()


def test_success_kernel_agrees_with_the_pure_predicate_on_success():
    placed = (CUP_BASE_XY["yellow"][0], CUP_BASE_XY["yellow"][1] + 0.10, TABLE_HEIGHT + 0.5 * CUP_HEIGHT)
    state = _success_scene(placed)
    done, first, _ = _run_success(state, hold_steps=1, steps=1)

    reference = move_cup_success(
        SuccessSpec(), TaskState(target_pos=placed, target_quat=(0, 0, 0, 1), reference_pos=state_reference(), gripper_open_ratio=1.0, side_sign=1.0), 1.0
    )
    assert reference.success
    assert bool(done[0]) is True
    assert int(first[0]) == 1


def state_reference() -> tuple[float, float, float]:
    """Position of the reference cup in the kernel test scene [m]."""
    return (CUP_BASE_XY["yellow"][0], CUP_BASE_XY["yellow"][1], TABLE_HEIGHT + 0.5 * CUP_HEIGHT)


@pytest.mark.parametrize(
    "target_pos, gripper_q, speed, expected",
    [
        ((CUP_BASE_XY["yellow"][0], 0.20, 0.20), 0.04, 0.0, False),      # lifted, not on the table
        ((CUP_BASE_XY["yellow"][0], -0.15, 0.045), 0.04, 0.0, False),    # wrong side
        ((CUP_BASE_XY["yellow"][0] + 0.20, 0.15, 0.045), 0.04, 0.0, False),  # not aligned in x
        ((CUP_BASE_XY["yellow"][0], 0.10, 0.045), 0.0, 0.0, False),      # still gripping
        ((CUP_BASE_XY["yellow"][0], 0.10, 0.045), 0.04, 0.5, False),     # still moving
        ((CUP_BASE_XY["yellow"][0], 0.10, 0.045), 0.04, 0.0, True),      # placed, released, still
    ],
)
def test_success_kernel_agrees_with_the_pure_predicate(target_pos, gripper_q, speed, expected):
    state = _success_scene(target_pos, gripper_q=gripper_q, speed=speed)
    done, _, _ = _run_success(state, hold_steps=1, steps=1)

    ratio = min(max((gripper_q - 0.0) / 0.04, 0.0), 1.0)
    reference = move_cup_success(
        SuccessSpec(),
        TaskState(
            target_pos=target_pos,
            target_quat=(0, 0, 0, 1),
            reference_pos=state_reference(),
            gripper_open_ratio=ratio,
            target_lin_vel=(0.0, speed, 0.0),
            side_sign=1.0,
        ),
        1.0,
    )
    assert reference.success is expected, "test data is inconsistent with the reference predicate"
    assert bool(done[0]) is expected


def test_success_latch_respects_the_hold_window():
    placed = (CUP_BASE_XY["yellow"][0], CUP_BASE_XY["yellow"][1] + 0.10, TABLE_HEIGHT + 0.5 * CUP_HEIGHT)
    state = _success_scene(placed)
    done, first, count = _run_success(state, hold_steps=5, steps=4)
    assert bool(done[0]) is False and int(first[0]) == -1

    state = _success_scene(placed)
    done, first, count = _run_success(state, hold_steps=5, steps=5)
    assert bool(done[0]) is True
    assert int(first[0]) == 5
    assert int(count[0]) == 5


# ---------------------------------------------------------------------------- gripper contact


def _force_array(rows: list[list[tuple[float, float, float]]]) -> wp.array:
    """Builds a ``(num_envs, num_fingers, 3)`` net-contact-force array [N]."""
    return wp.array(np.array(rows, dtype=np.float32), dtype=wp.vec3f, device=DEVICE)


class _ContactEnv:
    """The minimum the contact term touches: a device, an env count, and the sensor's own binding."""

    def __init__(self, rows: list[list[tuple[float, float, float]]]):
        self.num_envs = len(rows)
        self.device = DEVICE
        from types import SimpleNamespace
        self._forces = _force_array(rows)
        self.scene = {"contact": SimpleNamespace(sensor_names=["left", "right"])}
        self.robot_profile = SimpleNamespace(finger_bodies=("left", "right"))

    def contact_force_warps(self) -> wp.array:
        return self._forces


def test_gripper_contact_forces_kernel_writes_the_magnitude_per_jaw():
    """The observation is a magnitude, so a jaw at rest is exactly zero and a loaded one is its force norm."""
    forces = _force_array(
        [
            [(3.0, 4.0, 0.0), (0.0, 0.0, -12.0)],
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        ]
    )
    out = wp.zeros((2, 2), dtype=wp.float32, device=DEVICE)
    wp.launch(kernel=obs._gripper_contact_forces_kernel, dim=(2, 2), inputs=[forces, wp.array([0, 1], dtype=wp.int32, device=DEVICE), out], device=DEVICE)
    wp.synchronize()
    np.testing.assert_allclose(out.numpy()[0], [5.0, 12.0], atol=1e-5)
    np.testing.assert_allclose(out.numpy()[1], [0.0, 0.0], atol=1e-6)


def test_gripper_contact_term_preserves_the_two_named_jaw_contract():
    """The two-channel observation follows the robot profile rather than regex match order."""
    env = _ContactEnv([[(1.0, 0.0, 0.0), (0.0, 2.0, 0.0)]])
    out = wp.zeros((1, 2), dtype=wp.float32, device=DEVICE)
    obs.gripper_contact_forces(env, out)
    wp.synchronize()
    np.testing.assert_allclose(out.numpy()[0], [1.0, 2.0], atol=1e-6)


def test_gripper_contact_term_is_capture_parity():
    """The term runs inside the captured step loop, so eager and captured must not diverge."""
    rows = [[(3.0, 4.0, 0.0), (0.0, 0.0, -12.0)]]
    env = _ContactEnv(rows)
    out = wp.zeros((1, 2), dtype=wp.float32, device=DEVICE)
    obs.gripper_contact_forces(env, out)
    wp.synchronize()
    eager = out.numpy().copy()

    out.zero_()
    with wp.ScopedCapture() as capture:
        obs.gripper_contact_forces(env, out)
    wp.capture_launch(capture.graph)
    wp.synchronize()
    np.testing.assert_array_equal(out.numpy(), eager)


def test_success_kernel_is_capture_parity():
    placed = (CUP_BASE_XY["yellow"][0], CUP_BASE_XY["yellow"][1] + 0.10, TABLE_HEIGHT + 0.5 * CUP_HEIGHT)
    eager_done, eager_first, eager_count = _run_success(_success_scene(placed), hold_steps=3, steps=6, capture=False)
    captured_done, captured_first, captured_count = _run_success(
        _success_scene(placed), hold_steps=3, steps=6, capture=True
    )
    np.testing.assert_array_equal(eager_done, captured_done)
    np.testing.assert_array_equal(eager_first, captured_first)
    np.testing.assert_array_equal(eager_count, captured_count)


# ---------------------------------------------------------------------------- quaternion convention


def test_the_identity_orientation_is_scalar_last_and_that_is_what_makes_a_cup_upright():
    """Regression: the reset wrote ``quat[..., 0] = 1.0``, which is a 180° flip, not the identity.

    Every cup spawned upside down, and because success requires ``upright_score >= 0.95`` the task could not be
    completed *at all* — no exception, no warning, just an unwinnable task. These tests pin the convention to the
    predicate so the two cannot drift apart again.
    """
    import torch

    from tasks.move_cup.reset import identity_quat_xyzw

    quat = identity_quat_xyzw(3, torch.device("cpu"))
    assert quat.shape == (3, 4)
    assert quat[0].tolist() == [0.0, 0.0, 0.0, 1.0], "identity is (x, y, z, w) = (0, 0, 0, 1)"

    def upright(rows) -> list[float]:
        """Mirrors ``tasks.mdp.state.upright_score``: ``dot(R(q) @ +z, +z) = 1 - 2(x² + y²)``."""
        return [1.0 - 2.0 * (row[0] ** 2 + row[1] ** 2) for row in rows]

    assert upright(quat.tolist()) == [1.0, 1.0, 1.0], "a spawned cup must satisfy the upright predicate"
    flipped = [[1.0, 0.0, 0.0, 0.0]]  # the bug: the scalar written into the x slot
    assert upright(flipped) == [-1.0], "the old ordering scores -1, which no manipulation can ever satisfy"
    assert min(upright(flipped)) < 0.95
