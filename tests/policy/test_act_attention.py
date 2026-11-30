"""The attention split and the vision path: which memory a query divides over, and the frames it is read from.

The split is read from the numbers the model reports after a forward pass, and the vision path is exercised
against synthetic frames, so neither case depends on a dataset or on downloaded weights.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACT  # noqa: E402
from policy.encoders import CAMERA_GROUP  # noqa: E402

from _act_scene import _BATCH, _config, _observation  # noqa: E402


# ---------------------------------------------------------------------------- the vision path


# ---------------------------------------------------------------------------- the attention split


def test_the_attention_split_names_the_memory_it_divides() -> None:
    """Two tokens and one group per camera, known from the configuration — which is what lets a run declare the channel
    before the first step, when no attention exists yet."""
    state = ACT(_config()).eval()
    assert state.attention_groups() == ("latent", "observation")
    visual = ACT(_config(cameras=("wrist", "scene"))).eval()
    assert visual.attention_groups() == ("latent", "observation", "camera:wrist", "camera:scene")


def test_the_attention_shares_are_a_split_of_one_and_are_only_kept_when_asked() -> None:
    config = _config()
    model = ACT(config).eval()
    observation = _observation(config)
    with torch.no_grad():
        model(observation["policy"])
    assert model.attention_shares() is None, "a model nobody asked keeps no weights, so there is nothing to report"

    model.capture_attention = True
    with torch.no_grad():
        model(observation["policy"])
    shares = model.attention_shares()
    assert shares is not None and sorted(shares) == ["latent", "observation"]
    assert all(value >= 0.0 for value in shares.values())
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-4), "a softmax over the memory sums to one"
    # The softmax normalises over the *unmasked* positions only, so a padded memory's shares still sum to about one.
    model.capture_attention = False
    assert model.attention_shares() is None, "turning capture off forgets what it had"


def test_a_camera_s_share_is_the_sum_over_its_feature_cells() -> None:
    """The granularity the split is at: a share per *world* attended to, not one weight per cell of a feature map."""
    config = _config(cameras=("wrist", "scene"))
    model = ACT(config).eval()
    observation = _observation(config)
    torch.manual_seed(0)
    images = torch.rand(_BATCH, 2, 48, 64, 3)
    model.capture_attention = True
    with torch.no_grad():
        model(observation["policy"], sensed={CAMERA_GROUP: images})
    shares = model.attention_shares()
    assert shares is not None and list(shares) == list(model.attention_groups())
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-4)
    assert shares["camera:wrist"] > 0.0 and shares["camera:scene"] > 0.0, "two cameras, two things to look at"


def test_the_vision_path_answers_the_configured_shape_for_synthetic_frames() -> None:
    """Answers the configured shape for synthetic frames through the vision path.

    The image branch is implemented and trained (a model file that names cameras, `docs/09-policy` §7a), so what is
    still synthetic here is only the *test's* input — and deliberately so: the path this pins is the shape of the
    memory, one encoder per camera, not a particular dataset's pixels. ``pretrained`` stays off: what is measured is the
    shape of the path
    - one encoder per camera, each one's tokens flattened into the decoder's memory - and a test must not download
    weights to check it.
    """
    config = _config(cameras=("wrist", "scene"))
    model = ACT(config).eval()
    observation = _observation(config)
    torch.manual_seed(0)
    images = torch.rand(_BATCH, 2, 48, 64, 3)
    with torch.no_grad():
        prediction, is_pad_prediction, (mu, logvar) = model(observation["policy"], sensed={CAMERA_GROUP: images})
    assert tuple(prediction.shape) == (config.decoder_layers, _BATCH, config.chunk_size, config.action_dim)
    assert tuple(is_pad_prediction.shape) == (config.decoder_layers, _BATCH, config.chunk_size, 1)
    assert mu is None and logvar is None


def test_the_vision_path_refuses_a_frame_tensor_it_cannot_use() -> None:
    """Refuses the sensed inputs the vision path cannot use, rather than ignoring them.

    A dropped group, a missing one and a wrongly stacked one are all refused. The no-sensor refusal matters most: an
    array handed to a model that reads no sensed group would otherwise be ignored, and a visual run would look like it
    was training while the model never saw a frame.
    """
    state_config = _config()
    state_model = ACT(state_config)
    with pytest.raises(ValueError) as error:
        state_model(
            torch.zeros(_BATCH, state_config.observation_dim), sensed={CAMERA_GROUP: torch.zeros(_BATCH, 1, 48, 64, 3)}
        )
    assert "does not read" in str(error.value), str(error.value)
    visual_config = _config(cameras=("wrist", "scene"))
    visual_model = ACT(visual_config)
    with pytest.raises(ValueError) as error:
        visual_model(torch.zeros(_BATCH, visual_config.observation_dim))
    message = str(error.value)
    assert "camera" in message, message
    assert f"({_BATCH}, 2, height, width, 3)" in message, message
    with pytest.raises(ValueError) as error:
        visual_model(
            torch.zeros(_BATCH, visual_config.observation_dim), sensed={CAMERA_GROUP: torch.zeros(_BATCH, 3, 48, 64, 3)}
        )
    assert "arrives as" in str(error.value), str(error.value)
    # The channel axis is the encoders' own declaration, so a frame of another depth is refused here rather than inside
    # the first convolution.
    with pytest.raises(ValueError) as error:
        visual_model(
            torch.zeros(_BATCH, visual_config.observation_dim), sensed={CAMERA_GROUP: torch.zeros(_BATCH, 2, 48, 64, 1)}
        )
    assert "height, width, 3" in str(error.value), str(error.value)
