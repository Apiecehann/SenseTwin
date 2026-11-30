"""Recorded completion must hold consecutively (docs/09-policy §18c)."""
import pytest

from tools.score_charger_action_heads import held_success


def test_separated_contacts_do_not_count_as_sustained_success():
    failed = held_success([True] * 59 + [False] + [True] * 59, 60)
    assert not failed['success'] and failed['longest_passing_frames'] == 59
    passed = held_success([False] * 7 + [True] * 60, 60)
    assert passed['success'] and passed['first_success_row'] == 66
    assert not held_success([False] * 100, 60)['success']
    with pytest.raises(ValueError):
        held_success([True], 0)
