from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policy.charger_action_heads import chunk_start, make_projection
from tools.eval_charger_action_head import expert_reference_directory
from tools.score_charger_action_heads import score_terminal_hold


def test_hybrid_branches_and_temperature_receive_gradients():
    config = dict(cameras=['scene', 'wrist'], feature_shape=[8, 16, 16], projection_dim=256,
                  spatial_neck='hybrid_spatial', hybrid_spatial=dict(hidden=16))
    projection = make_projection(config)
    state = torch.randn(3, 16)
    x = projection(dict(features=torch.randn(3, 2, 8, 16, 16), agent_pos=state))
    assert x.shape == (3, 528)
    torch.testing.assert_close(x[:, -16:], state)
    x.square().mean().backward()
    for camera in projection.visual:
        for tensor in (camera.local[0].weight, camera.keypoints[1].log_temperature,
                       camera.keypoints[0].weight, camera.appearance[2].weight):
            assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_lag_bound_at_replanning_and_reset():
    measured = torch.tensor([[1., 2., 3.]])
    previous = measured + torch.tensor([[.2, -.1, .01]])
    expected = measured + torch.tensor([[.08, -.08, .01]])
    torch.testing.assert_close(chunk_start(measured, previous, .08), expected)
    assert chunk_start(measured, None, .08) is measured
    assert chunk_start(measured, previous) is previous


@pytest.mark.parametrize(('online', 'same', 'tail', 'success'), [
    (True, True, 59, True), (False, True, 59, False), (True, False, 59, False),
    (True, True, 58, False), (True, True, 0, False)])
def test_hold_with_unrecorded_terminal_observation(online, same, tail, success):
    mask = np.zeros(100, dtype=bool)
    if tail:
        mask[-tail:] = True
    if tail == 0:
        mask[:59] = True
    event = SimpleNamespace(success=online, length=100, step=99,
                            extra=dict(terminated=True, first_success_step=100))
    score = score_terminal_hold(mask, 60, [event], 99, same_predicate=same)
    assert score['success'] is success and score['first_success_row'] is None
    assert score['longest_passing_frames'] == (tail or 59)


def test_historical_reference_works_from_clean_path(tmp_path):
    clean = tmp_path / 'layouts'
    old = tmp_path / 'layouts\r'
    old.mkdir()
    assert expert_reference_directory(clean) == clean
    assert expert_reference_directory(old) == clean and clean.samefile(old)
    clean.unlink()
    clean.mkdir()
    with pytest.raises(ValueError, match='Ambiguous'):
        expert_reference_directory(old)


def test_first_open_height_uses_command_transition_after_lift_near_socket():
    from tools.score_charger_action_heads import first_open_error

    grip = np.array([-1, 1, -1, 1, -1, 1, 1])
    displacement = np.zeros((7, 3))
    displacement[3, 0] = .04
    displacement[5, 2] = .022
    lifted = np.arange(7) >= 2
    assert first_open_error(grip, displacement, lifted) == dict(row=5, height_above_goal_mm=22.)
    assert first_open_error(np.ones(7), displacement, lifted) is None
