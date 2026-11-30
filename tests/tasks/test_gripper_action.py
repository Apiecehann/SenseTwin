"""The gripper action's width channel, on synthetic data (no simulator, no assets).

A parallel-jaw gripper commanded from open to closed in one control step arrives at the object at full servo authority,
and this task's contact is roughly 47× stiffer than the finger servo, so that arrival is an impact rather than a grasp.
The fix is not a fixed rate — measured, a fixed rate costs cup lift — but a channel the controller can steer: a *width*, so
the controller can ramp fast while the jaws are clear, slowly once they touch, and stop where the measured force says to.

These tests pin the channel's contract, which is what makes that possible:

* the endpoints are the configured widths, and the mapping is affine and invertible;
* the channel saturates instead of driving past an endpoint;
* the optional per-step limit bounds how fast the width may fall, and nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("warp")
import warp as wp  # noqa: E402

from tasks.mdp.actions import (  # noqa: E402
    GripperWidthAction,
    _process_gripper_width_kernel,
    _reset_gripper_target_to_open,
)

DEVICE = "cuda:0" if wp.get_cuda_devices() else "cpu"

OPEN_Q = 0.04
CLOSED_Q = 0.026
NUM_ENVS = 2
NUM_JOINTS = 2


def _arrays() -> tuple[wp.array, wp.array, wp.array, wp.array, wp.array]:
    """Builds ``(actions, open_command, closed_command, raw, processed)``."""
    return (
        wp.zeros((NUM_ENVS, 1), dtype=wp.float32, device=DEVICE),
        wp.full(NUM_JOINTS, OPEN_Q, dtype=wp.float32, device=DEVICE),
        wp.full(NUM_JOINTS, CLOSED_Q, dtype=wp.float32, device=DEVICE),
        wp.zeros((NUM_ENVS, 1), dtype=wp.float32, device=DEVICE),
        wp.full((NUM_ENVS, NUM_JOINTS), OPEN_Q, dtype=wp.float32, device=DEVICE),
    )


def _step(
    actions: wp.array,
    open_command: wp.array,
    closed_command: wp.array,
    raw: wp.array,
    processed: wp.array,
    max_close_step: float,
) -> None:
    """Runs one ``process_actions`` equivalent."""
    wp.launch(
        kernel=_process_gripper_width_kernel,
        dim=NUM_ENVS,
        inputs=[actions, 0, open_command, closed_command, max_close_step, raw, processed],
        device=DEVICE,
    )


def _values(processed: wp.array) -> np.ndarray:
    return processed.numpy()


@pytest.mark.parametrize(
    ("channel", "expected"),
    [(-1.0, CLOSED_Q), (0.0, 0.5 * (OPEN_Q + CLOSED_Q)), (1.0, OPEN_Q)],
)
def test_the_channel_maps_affinely_onto_the_two_widths(channel, expected):
    """``-1`` is the closed endpoint, ``+1`` the open one, and the middle is the middle."""
    actions, open_command, closed_command, raw, processed = _arrays()
    actions.fill_(channel)
    _step(actions, open_command, closed_command, raw, processed, 0.0)
    assert _values(processed)[0, 0] == pytest.approx(expected)


def test_both_jaws_follow_the_one_channel():
    """The channel drives every gripper joint, which is why it needs one dimension and not one per joint."""
    actions, open_command, closed_command, raw, processed = _arrays()
    actions.fill_(-1.0)
    _step(actions, open_command, closed_command, raw, processed, 0.0)
    row = _values(processed)[0]
    assert row[0] == pytest.approx(row[1]) == pytest.approx(CLOSED_Q)


def test_an_out_of_range_channel_saturates():
    """A controller asking for -2 gets the closed endpoint, not a target past the mechanical stop."""
    actions, open_command, closed_command, raw, processed = _arrays()
    actions.fill_(-4.0)
    _step(actions, open_command, closed_command, raw, processed, 0.0)
    assert _values(processed)[0, 0] == pytest.approx(CLOSED_Q)
    assert _values(raw)[0, 0] == pytest.approx(-1.0), "the raw channel is reported clipped"


def test_the_close_limit_bounds_the_fall_but_not_the_rise():
    """``max_close_step`` is a safety limit on closing only: reopening is never delayed by it."""
    actions, open_command, closed_command, raw, processed = _arrays()
    step = 0.0005

    actions.fill_(-1.0)
    previous = _values(processed)[0, 0]
    for _ in range(40):
        _step(actions, open_command, closed_command, raw, processed, step)
        current = _values(processed)[0, 0]
        assert previous - current <= step + 1e-6, "a closing step may never exceed the limit"
        previous = current
    assert _values(processed)[0, 0] == pytest.approx(CLOSED_Q), "the limit must still reach the endpoint"

    actions.fill_(1.0)
    _step(actions, open_command, closed_command, raw, processed, step)
    assert _values(processed)[0, 0] == pytest.approx(OPEN_Q), "one open step fully reopens"


def test_the_inverse_mapping_round_trips():
    """A controller decides a width and has to emit a channel; getting that wrong would misreport every grip force."""
    term = GripperWidthAction.__new__(GripperWidthAction)
    term._open_command = wp.full(1, OPEN_Q, dtype=wp.float32, device=DEVICE)
    term._closed_command = wp.full(1, CLOSED_Q, dtype=wp.float32, device=DEVICE)

    # The endpoints live in float32 on the device, so the mapping is exact only to that precision.
    assert term.width_to_action(OPEN_Q) == pytest.approx(1.0, abs=1e-6)
    assert term.width_to_action(CLOSED_Q) == pytest.approx(-1.0, abs=1e-6)
    assert term.width_to_action(0.5 * (OPEN_Q + CLOSED_Q)) == pytest.approx(0.0, abs=1e-6)


def test_reset_reopens_the_target_rather_than_leaving_it():
    """A fresh episode must start with the jaws open, not wherever the last action left them."""
    actions, open_command, closed_command, raw, processed = _arrays()
    actions.fill_(-1.0)
    _step(actions, open_command, closed_command, raw, processed, 0.0)

    mask = wp.array(np.array([True, False]), dtype=wp.bool, device=DEVICE)
    wp.launch(
        kernel=_reset_gripper_target_to_open,
        dim=(NUM_ENVS, NUM_JOINTS),
        inputs=[mask, open_command, processed],
        device=DEVICE,
    )
    values = _values(processed)
    assert values[0, 0] == pytest.approx(OPEN_Q), "the masked environment reopens"
    assert values[1, 0] == pytest.approx(CLOSED_Q), "an unmasked environment keeps its target"
