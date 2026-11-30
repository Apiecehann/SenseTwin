"""The occlusion method's own arithmetic: what the answer loses when a block of the frame is hidden.

Occlusion asks the model directly instead of its derivative, so it is measured on the same stand-in whose answer is
written down: a block's weight is the drop it caused over its own area, the blocks cover the frame's own edges, and one
environment's block never lands in another's. ``_attribution_scene`` holds the stand-in; the rest of the arithmetic and
the real ACT are `tests/policy/test_attribution.py`'s.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy.attribution import (  # noqa: E402
    METHOD_OCCLUSION,
    pixel_weight,
)
from policy.encoders import CAMERA_GROUP  # noqa: E402

from _attribution_scene import _CHANNELS, _HEIGHT, _WIDTH, _Linear, _frames, _masked

# ------------------------------------------------------------------ occlusion


def test_occlusion_finds_the_block_the_answer_is_made_of() -> None:
    """A block's weight is the mean per-pixel drop it caused: the sum of the pixels it hid over its own area."""
    box = (2, 4, 6, 8)
    policy = _Linear(_masked(box=box))
    frames = _frames()
    weight = pixel_weight(
        policy,
        {"policy": torch.zeros(1, 4)},
        frames,
        method=METHOD_OCCLUSION,
        baseline="black",
        patch=2,
        stride=2,
    )
    block = float(frames[0, 0, 2:4, 4:6, :].sum()) / 4.0
    assert float(weight[0, 0, 2, 4]) == pytest.approx(block, rel=1e-5), "the block that covers the box"
    hidden = float(frames[0, 0, box[0] : box[2], box[1] : box[3], :].sum())
    assert float(weight[0, 0, box[0] : box[2], box[1] : box[3]].sum()) == pytest.approx(hidden, rel=1e-5)
    outside = weight.clone()
    outside[0, 0, box[0] : box[2], box[1] : box[3]] = 0.0
    assert float(outside.abs().max()) == pytest.approx(0.0, abs=1e-6), "and no other block costs anything"


def test_a_one_pixel_occlusion_partition_sums_to_the_answers_whole_change() -> None:
    """Hiding every pixel on its own: the weights are the drops themselves, and they add up to the whole change."""
    policy = _Linear(_masked(box=(0, 0, _HEIGHT, _WIDTH)))
    frames = _frames()
    weight = pixel_weight(
        policy,
        {"policy": torch.zeros(1, 4)},
        frames,
        method=METHOD_OCCLUSION,
        baseline="black",
        patch=1,
        stride=1,
    )
    with torch.no_grad():
        change = float(policy({}, sensed={CAMERA_GROUP: frames})) - float(
            policy({}, sensed={CAMERA_GROUP: torch.zeros_like(frames)})
        )
    assert float(weight.sum()) == pytest.approx(change, rel=1e-5)


def test_overlapping_occlusion_blocks_average_over_the_pixels_they_share() -> None:
    """A block grid finer than its blocks is allowed, and a pixel's weight is the mean over the blocks covering it."""
    policy = _Linear(_masked(box=(0, 0, _HEIGHT, _WIDTH)))
    frames = _frames()
    weight = pixel_weight(
        policy,
        {"policy": torch.zeros(1, 4)},
        frames,
        method=METHOD_OCCLUSION,
        baseline="black",
        patch=4,
        stride=2,
        chunk=2,
    )
    # A 4x4 block at a stride of 2 over 8x12 starts at rows (0, 2, 4) and columns (0, 2, 4, 6, 8). The top-left corner is
    # covered by the one block that starts there, and the pixel two in from it is covered by the four blocks starting at
    # rows 0 and 2 and columns 0 and 2 — which is what "averaged over the pixels they share" has to mean.
    block = lambda top, left: float(frames[0, 0, top : top + 4, left : left + 4, :].sum()) / 16.0  # noqa: E731
    assert float(weight[0, 0, 0, 0]) == pytest.approx(block(0, 0), rel=1e-5)
    shared = [(0, 0), (0, 2), (2, 0), (2, 2)]
    assert float(weight[0, 0, 2, 2]) == pytest.approx(sum(block(*origin) for origin in shared) / 4.0, rel=1e-5)
    assert tuple(weight.shape) == (1, 1, _HEIGHT, _WIDTH)
    assert float(weight[0, 0, 7, 11]) > 0.0, "the last row and column are covered by the pulled-back block"


def test_the_occlusion_blocks_cover_the_frames_own_edges() -> None:
    """A frame that is not a whole number of blocks still has every pixel in one: the last block is pulled back."""
    from policy.attribution import _blocks

    assert _blocks(270, 30, 30) == [0, 30, 60, 90, 120, 150, 180, 210, 240]
    assert _blocks(271, 30, 30)[-1] == 241
    assert _blocks(271, 30, 30)[-1] + 30 == 271
    assert _blocks(10, 30, 30) == [0], "a block wider than the frame is the frame"


def test_every_environment_of_a_batch_gets_its_own_frames_occluded() -> None:
    """The variants are stacked environment-major, and the bug this pins is one environment's block landing in another's.

    Two environments whose bright square is in opposite corners: each one's weight has to be high where *its* square is.
    """
    frames = torch.zeros(2, 1, 8, 8, 3)
    frames[0, 0, 0:2, 0:2, :] = 1.0
    frames[1, 0, 6:8, 6:8, :] = 1.0
    policy = _Linear(torch.ones(1, 8, 8, 3))
    weight = pixel_weight(
        policy, {"policy": torch.zeros(2, 4)}, frames, method=METHOD_OCCLUSION, baseline="black", patch=2, stride=2
    )
    assert float(weight[0, 0, 0, 0]) > 0.0
    assert float(weight[0, 0, 6, 6]) == pytest.approx(0.0, abs=1e-6)
    assert float(weight[1, 0, 6, 6]) > 0.0
    assert float(weight[1, 0, 0, 0]) == pytest.approx(0.0, abs=1e-6)


def test_occlusion_hides_a_block_in_one_camera_and_not_in_the_others() -> None:
    """Two views are two sensors: hiding a rectangle in both measures the pair, and that is not either one's weight.

    The stand-in's answer reads the first camera alone, so a block hidden in the *second* one cannot change it — a map
    for that camera that is not zero is a map that inherited the first camera's dependence.
    """
    weights = torch.zeros(2, _HEIGHT, _WIDTH, _CHANNELS)
    weights[0] = 1.0
    policy = _Linear(weights)
    frames = _frames(cameras=2)
    weight = pixel_weight(
        policy,
        {"policy": torch.zeros(1, 4)},
        frames,
        method=METHOD_OCCLUSION,
        baseline="black",
        patch=2,
        stride=2,
    )
    assert float(weight[0, 0].sum()) > 0.0, "the camera the answer reads has a weight"
    assert float(weight[0, 1].abs().max()) == pytest.approx(0.0), "the one it does not read has none"
