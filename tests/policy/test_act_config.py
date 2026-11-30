"""The ACT configuration: what is refused before a model is built, and what survives its stored form.

Every case here reads the configuration alone, so no model is constructed and no tensor is built: a refusal
is a shape or a name that would otherwise surface much later, inside a matmul or a checkpoint load.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACTConfig  # noqa: E402
from policy.encoders import EncoderCfg  # noqa: E402

from _act_scene import _config  # noqa: E402


# ---------------------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"hidden_dim": 12, "nheads": 8}, "does not divide into 8 heads"),
        ({"chunk_size": 0}, "chunk_size is positive"),
        ({"dropout": 1.0}, "dropout is in [0, 1)"),
        ({"kl_weight": -1.0}, "kl_weight is non-negative"),
        ({"cameras": ("wrist",), "backbone": "resnet199"}, "unknown backbone"),
        ({"pretrained": True}, "no backbone to load"),
        ({"hidden_dim": 10}, "divisible by 4"),
        # The encoder tier's own refusals: every one of them is answerable from the configuration alone, before a model
        # is built and long before a dataset is read (policy/encoders.py, docs/09-policy §7b, §12).
        ({"encoders": (EncoderCfg(source="wrist", model="resnet18"),)}, "do not hold"),
        ({"cameras": ("wrist",), "encoders": (EncoderCfg(source="head", model="resnet18"),)}, "do not hold"),
        (
            {
                "cameras": ("wrist",),
                "encoders": (EncoderCfg(source="wrist", model="resnet18"), EncoderCfg(source="wrist", model="resnet34")),
            },
            "two encoders",
        ),
        ({"cameras": ("wrist",), "encoders": (EncoderCfg(source="wrist", model="resnet18", in_chans=1),)}, "carries"),
        (
            {
                "cameras": ("wrist", "scene"),
                "encoders": (
                    EncoderCfg(source="wrist", model="resnet18"),
                    EncoderCfg(source="scene", model="resnet18", in_chans=1),
                ),
            },
            "one channel count",
        ),
        (
            {"cameras": ("wrist",), "encoders": (EncoderCfg(source="wrist", model="resnet199"),)},
            "unknown backbone",
        ),
    ],
)
def test_a_configuration_that_cannot_be_built_is_refused(overrides: dict[str, Any], fragment: str) -> None:
    """Refuses a configuration whose shape cannot exist or whose name means nothing.

    Each refusal is a shape or a name that would otherwise fail much later, inside a matmul or a checkpoint load. The
    two that are not dimensions are the ones a stored configuration can carry: a backbone name nothing implements, and
    pretrained weights asked for by a state-only model, which has no backbone to load them into. The sine-table width
    is separate from the head count because a hidden width can divide by the heads and still not pair up.

    The encoder ones are the same kind of check one level down: an encoder for a camera the model never reads, two
    encoders for one camera, and a channel count the camera observation group does not carry — all of which would
    otherwise be discovered as a tensor of the wrong shape somewhere inside a forward pass.
    """
    with pytest.raises(ValueError) as error:
        _config(**overrides)
    assert fragment in str(error.value), str(error.value)


def test_a_configuration_round_trips_through_its_dictionary() -> None:
    """Round-trips the configuration through the dictionary a checkpoint stores.

    A field lost in either direction rebuilds a different model. The dataclass is frozen, which makes equality value
    equality over every field, including the camera tuple that has to survive ``to_dict``'s list form and the encoders
    that have to survive as a list of dictionaries.
    """
    config = _config(
        cameras=("wrist", "scene"),
        backbone="resnet18",
        encoders=(
            EncoderCfg(source="wrist", name="timm", model="vit_tiny_patch16_224", pretrained=True, frozen=True),
        ),
    )
    payload = config.to_dict()
    assert payload["cameras"] == ["wrist", "scene"]
    assert payload["encoders"] == [
        {
            "source": "wrist",
            "group": "camera",
            "name": "timm",
            "model": "vit_tiny_patch16_224",
            "pretrained": True,
            "frozen": True,
            "in_chans": 3,
            "resize": True,
            "options": {},
        }
    ]
    assert ACTConfig.from_dict(payload) == config
    assert ACTConfig.from_dict(_config().to_dict()) == _config(), "a state-only model carries no encoders"
