"""The move-cup success predicate, tested without a simulator.

Pure tests: no torch, no warp, no ``isaaclab``. They pin the semantics ported from the ViTaForge reference task, so a
future change to the predicate is a visible change to these expectations rather than a silent shift in what "solved"
means.
"""

from __future__ import annotations

import pytest

from tasks.spec import SuccessSpec
from tasks.interfaces import TaskState
from tasks.move_cup.success import SuccessHoldState, apply_success_hold, move_cup_success

TARGET = (0.36, 0.10, 0.045)
REFERENCE = (0.36, 0.00, 0.045)
IDENTITY = (0.0, 0.0, 0.0, 1.0)


def _state(**overrides) -> TaskState:
    """Builds a successful state, with per-test overrides."""
    fields = {
        "target_pos": TARGET,
        "target_quat": IDENTITY,
        "reference_pos": REFERENCE,
        "gripper_open_ratio": 1.0,
        "target_lin_vel": (0.0, 0.0, 0.0),
        "side_sign": 1.0,
    }
    fields.update(overrides)
    return TaskState(**fields)


def test_placed_beside_reference_succeeds():
    check = move_cup_success(SuccessSpec(), _state(), side_sign=1.0)
    assert check.success
    assert check.failed_conditions() == ()
    assert check.side_gap == pytest.approx(0.10)


def test_too_high_off_the_table_fails():
    check = move_cup_success(SuccessSpec(), _state(target_pos=(0.36, 0.10, 0.20)), side_sign=1.0)
    assert not check.on_table_ok
    assert "on_table" in check.failed_conditions()


def test_tipped_cup_fails():
    tipped = (0.70710678, 0.0, 0.0, 0.70710678)  # 90 degrees about x
    check = move_cup_success(SuccessSpec(), _state(target_quat=tipped), side_sign=1.0)
    assert not check.upright_ok
    assert "upright" in check.failed_conditions()


def test_wrong_side_fails():
    check = move_cup_success(SuccessSpec(), _state(target_pos=(0.36, -0.10, 0.045)), side_sign=1.0)
    assert not check.on_selected_side_ok
    assert check.side_gap == pytest.approx(-0.10)


def test_mirrored_side_command_inverts_the_requirement():
    check = move_cup_success(SuccessSpec(side="right"), _state(target_pos=(0.36, -0.10, 0.045)), side_sign=-1.0)
    assert check.success


def test_misaligned_in_x_fails():
    check = move_cup_success(SuccessSpec(), _state(target_pos=(0.36 + 0.05, 0.10, 0.045)), side_sign=1.0)
    assert not check.x_ok
    assert check.x_error == pytest.approx(0.05)


def test_still_closed_gripper_fails():
    check = move_cup_success(SuccessSpec(), _state(gripper_open_ratio=0.5), side_sign=1.0)
    assert not check.gripper_open_ok


def test_nudged_cup_fails_the_minimum_gap():
    """The deliberate deviation from the reference: a 1 mm sideways nudge is not a move."""
    check = move_cup_success(SuccessSpec(), _state(target_pos=(0.36, 0.001, 0.045)), side_sign=1.0)
    assert not check.on_selected_side_ok

    permissive = move_cup_success(SuccessSpec(min_side_gap=0.0), _state(target_pos=(0.36, 0.001, 0.045)), side_sign=1.0)
    assert permissive.on_selected_side_ok


def test_moving_cup_fails_the_stability_check():
    check = move_cup_success(SuccessSpec(), _state(target_lin_vel=(0.0, 0.5, 0.0)), side_sign=1.0)
    assert not check.stable_ok
    assert "stable" in check.failed_conditions()


def test_check_record_matches_reference_key_names():
    payload = move_cup_success(SuccessSpec(), _state(), side_sign=1.0).to_dict()
    for key in ("target_on_table_ok", "target_upright_ok", "signed_y_gap", "target_x_error", "gripper_open_percentage"):
        assert key in payload


def test_hold_latches_only_after_the_hold_window():
    state = SuccessHoldState()
    for step in range(3):
        state = apply_success_hold(state, predicate_true=True, hold_steps=5, current_step=step)
        assert state.first_success_step == -1

    for step in range(3, 5):
        state = apply_success_hold(state, predicate_true=True, hold_steps=5, current_step=step)
    assert state.first_success_step == 4


def test_hold_resets_when_the_predicate_breaks():
    state = SuccessHoldState(hold_counter=3, first_success_step=-1)
    state = apply_success_hold(state, predicate_true=False, hold_steps=5, current_step=3)
    assert state == SuccessHoldState(hold_counter=0, first_success_step=-1)


def test_hold_is_sticky_once_latched():
    latched = SuccessHoldState(hold_counter=5, first_success_step=4)
    assert apply_success_hold(latched, predicate_true=False, hold_steps=5, current_step=9) == latched
