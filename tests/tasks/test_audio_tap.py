"""A strike schedule alone cannot satisfy supported tapping."""

import pytest

from tasks.audio_physical.tap import supported_completion


@pytest.mark.parametrize("change", [
    {"impacts": 2}, {"gap": 0.0}, {"speed": 0.02},
    {"displacement": 0.03}, {"upright": 0.9},
])
def test_completion_requires_impacts_withdrawal_and_stable_support(change):
    state = dict(impacts=3, gap=0.06, speed=0.001, displacement=0.001, upright=1.0)
    assert supported_completion(**state)
    state.update(change)
    assert not supported_completion(**state)
