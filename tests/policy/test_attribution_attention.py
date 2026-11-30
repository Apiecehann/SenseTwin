"""The attention method: the decoder's own map, laid back onto the picture.

Attention is not an attribution of the answer — it says where the model read — and the one thing it has to get right is
where its cells land: nearest-neighbour on the feature grid, one map per camera in the configuration's own order, and a
model that keeps no attention refused by name. ``_attribution_scene`` holds the stand-in; the real ACT's own grid is
`tests/policy/test_attribution.py`'s.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy.attribution import (  # noqa: E402
    METHOD_ATTENTION,
    pixel_weight,
)

from _attribution_scene import _HEIGHT, _WIDTH, _Attending, _Linear, _frames, _weights

# ------------------------------------------------------------------ attention


def test_the_attention_map_is_nearest_neighbour_on_the_feature_grid() -> None:
    """A cell's weight is the weight of every pixel it covers, and no interpolation invents one between cells."""
    maps = (torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),)
    policy = _Attending(_weights(), maps)
    frames = _frames(height=8, width=12)
    weight = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, frames, method=METHOD_ATTENTION)
    assert tuple(weight.shape) == (1, 1, 8, 12)
    expected = maps[0][0].repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)
    assert torch.allclose(weight[0, 0], expected)


def test_each_camera_is_given_the_attention_map_of_its_own_encoder() -> None:
    """Two cameras are two sensors: the maps are assigned in the configuration's own order."""
    maps = (torch.ones(1, 2, 2), torch.full((1, 2, 2), 2.0))
    policy = _Attending(_weights(cameras=2), maps)
    weight = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, _frames(cameras=2), method=METHOD_ATTENTION)
    assert tuple(weight.shape) == (1, 2, _HEIGHT, _WIDTH)
    assert float(weight[0, 0].mean()) == pytest.approx(1.0)
    assert float(weight[0, 1].mean()) == pytest.approx(2.0)


def test_a_model_without_attention_is_refused_by_name() -> None:
    """The gradient methods need a differentiable model; the attention one needs a model that keeps its own weights."""
    policy = _Linear(_weights())
    with pytest.raises(ValueError, match="camera_attention"):
        pixel_weight(policy, {"policy": torch.zeros(1, 4)}, _frames(), method=METHOD_ATTENTION)
