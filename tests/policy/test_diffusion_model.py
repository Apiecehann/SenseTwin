"""What a diffusion model's configuration may state, and how a camera's frames reach its network.

**Why this file exists.** The sampler's arithmetic is `tests/policy/test_diffusion.py`'s; what is left here is the
model's own construction — every field a configuration refuses by name, the dictionary a checkpoint stores it as,
and the two ways a camera is declared: through the encoder tier the model shares with ACT, and the catalogue ViT
that is one of its entries. A configuration that reaches a convolution with a shape that cannot exist is the
failure these cases name instead.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy import (  # noqa: E402
    DENOISERS,
    DenoiserCfg,
    DiffusionConfig,
    DiffusionPolicy,
)
from policy.encoders import CAMERA_GROUP, ENCODERS, EncoderCfg  # noqa: E402

from _diffusion_scene import _Pooled, _config, _normalizer, _policy  # noqa: E402


# ---------------------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"chunk_size": 0}, "chunk_size is positive"),
        ({"embed_dim": 9}, "width is even"),
        ({"beta_start": 0.5, "beta_end": 0.1}, "start is at most the end"),
        ({"beta_end": 1.0}, "variance in (0, 1)"),
        ({"diffusion_steps": 4, "inference_steps": 8}, "more rungs than the schedule has steps"),
        ({"sensors": "wrist"}, "SensorsCfg"),
        ({"denoiser": "unet"}, "DenoiserCfg"),
    ],
)
def test_a_configuration_that_cannot_be_built_is_refused(overrides: dict[str, object], fragment: str) -> None:
    """Refuses a shape that cannot exist, naming it: every one of these would otherwise fail inside a convolution."""
    with pytest.raises((ValueError, TypeError)) as error:
        _config(**overrides)
    assert fragment in str(error.value), str(error.value)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"chunk_size": 6, "denoiser": DenoiserCfg(width=16, depth=3, n_groups=8)}, "does not halve"),
        ({"denoiser": DenoiserCfg(width=12, n_groups=8)}, "do not divide into 8 group(s)"),
        ({"denoiser": DenoiserCfg(width=16, depth=2, kernel_size=4)}, "window is odd"),
        ({"denoiser": DenoiserCfg(name="vit", width=12, depth=2, heads=8)}, "does not divide into 8 head(s)"),
    ],
)
def test_a_denoiser_shape_that_cannot_be_built_is_refused_by_name(
    overrides: dict[str, object], fragment: str
) -> None:
    """A rule that relates the horizon to the block, or two of the block's own fields, is refused where it is built.

    The window's parity, the horizon's halving and the width's divisibility into heads are facts about a *block* and not
    about the model, so they are stated by `policy.denoisers.build_denoiser` and reached by building the model — which is
    what a run does immediately after stating its configuration. The same place an encoder block checks its own shape
    (`policy.encoders.ResNetEncoder` refuses a channel count that is not three).
    """
    with pytest.raises(ValueError) as error:
        _policy(_config(**overrides))
    assert fragment in str(error.value), str(error.value)


def test_a_configuration_round_trips_through_its_dictionary() -> None:
    """Every field survives the dictionary a checkpoint stores, the denoiser and the sensor side as nested objects."""
    from policy.encoders import SensorsCfg

    config = _config(
        denoiser=DenoiserCfg(name="vit", width=64, depth=4, heads=4),
        sensors=SensorsCfg(cameras=("wrist",), backbone="resnet34"),
    )
    payload = config.to_dict()
    assert payload["denoiser"]["name"] == "vit" and payload["denoiser"]["width"] == 64
    assert payload["denoiser"]["heads"] == 4, "the block's own shape is in the file, not only its name"
    assert payload["sensors"]["cameras"] == ["wrist"]
    assert payload["sensors"]["backbone"] == "resnet34"
    assert DiffusionConfig.from_dict(payload) == config
    assert DiffusionConfig.from_dict(_config().to_dict()) == _config(), "a state-only model carries an empty sensor side"


def test_a_stored_configuration_from_before_the_denoiser_tier_is_refused_by_name() -> None:
    """A file whose denoiser was four flat fields is refused rather than half-read.

    A checkpoint written before the shape moved under `denoiser` states `hidden_dim`, `levels`, `kernel_size` and
    `n_groups` at the top level. Reading it would need a translation nobody wrote down and would report a network whose
    record of itself is in a shape this version does not write, so the keys are named and the nested form is what the
    message asks for — the same choice the sensor rename made, one commit earlier.
    """
    payload = _config().to_dict()
    shape = payload.pop("denoiser")
    payload.update(
        {
            "hidden_dim": shape["width"],
            "levels": shape["depth"],
            "kernel_size": shape["kernel_size"],
            "n_groups": shape["n_groups"],
        }
    )
    with pytest.raises(ValueError) as error:
        DiffusionConfig.from_dict(payload)
    assert "hidden_dim" in str(error.value) and "denoiser" in str(error.value)


# ---------------------------------------------------------------------------- the cameras


@pytest.mark.parametrize("denoiser", sorted(DENOISERS))
def test_a_visual_model_reads_its_frames_through_the_encoder_tier(denoiser: str, monkeypatch) -> None:
    """Frames reach the network as one vector per camera, and the configuration says which block read them.

    The camera path is the encoder tier's, so this is the same seam ACT reads through: one block per view, named in the
    configuration, with the frames handed over in the renderer's layout and prepared by the block itself. Run for both
    denoisers, because the condition is the model's and not the block's: which one is named must not change how a camera
    arrives, only what is done with the condition afterwards.
    """
    from policy.encoders import SensorsCfg

    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _config(
        chunk_size=8,
        denoiser=DenoiserCfg(name=denoiser, width=16, depth=2, heads=4),
        sensors=SensorsCfg(
            cameras=("wrist", "scene"),
            encoders=(
                EncoderCfg(source="wrist", name="probe", model="test", options={"tokens": 3}),
                EncoderCfg(source="scene", name="probe", model="test", options={"tokens": 5}),
            ),
        ),
    )
    assert config.condition_dim() == 2 * config.embed_dim + 2 * config.denoiser.width
    assert config.sensors.encoder_summary() == ("wrist=probe:test", "scene=probe:test")
    torch.manual_seed(0)
    policy = DiffusionPolicy(config, _normalizer(), groups=("policy",))
    assert policy.cameras == ("wrist", "scene")
    assert policy.sensor_channels(CAMERA_GROUP) == 3
    assert policy.model.encoders[0].output_dim == config.denoiser.width, "a sensed vector is the denoiser's own width"
    frames = torch.rand(2, 2, 32, 40, 3)
    answer = policy.act({"policy": torch.randn(2, 5)}, sensed={CAMERA_GROUP: frames})
    assert tuple(answer.shape) == (2, 8, 3)
    with pytest.raises(ValueError, match="none was handed over"):
        policy.act({"policy": torch.randn(2, 5)})
    # One answered chunk is the ladder's worth of passes, each of them reading both cameras' frames.
    calls = {"count": 0}

    def counted(module, args, output):
        """Counts one call into the first camera's encoder."""
        calls["count"] += 1

    handle = policy.model.encoders[0].register_forward_hook(counted)
    policy.act({"policy": torch.randn(2, 5)}, sensed={CAMERA_GROUP: frames})
    handle.remove()
    assert calls["count"] == policy.inference_steps


def test_a_diffusion_policy_reads_a_camera_through_a_catalogue_vit() -> None:
    """The *other* ViT axis: the observation encoder, which is the encoder tier's and not a denoiser's.

    "unet and vit" names two different questions, and this is the second one: which block reads a camera's frames. It is a
    configuration entry (`policy.encoders`, §7b) and it is the model's rather than ACT's, so the same dataset trains a
    diffusion policy through the torchvision ResNet and through a pretrained-catalogue Vision Transformer. At random
    weights, so the test needs no network; the two facts a ViT states about itself are asserted: a fixed input size, which
    the frames are resized to, and no position embedding of ours, because the model added its own.
    """
    pytest.importorskip("timm")
    from policy.encoders import SensorsCfg

    config = _config(
        denoiser=DenoiserCfg(name="vit", width=16, depth=2, heads=4),
        sensors=SensorsCfg(
            cameras=("wrist",),
            encoders=(EncoderCfg(source="wrist", name="timm", model="vit_tiny_patch16_224"),),
        ),
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(config, _normalizer(), groups=("policy",))
    encoder = policy.model.encoders[0]
    assert encoder.input_size == (224, 224), "a ViT's position embedding has one entry per patch, so it is fixed-size"
    assert encoder.grid is False, "a token sequence is not a grid, and its own position is already in its features"
    assert config.condition_dim() == 2 * config.embed_dim + config.denoiser.width
    answer = policy.act({"policy": torch.randn(2, 5)}, sensed={CAMERA_GROUP: torch.rand(2, 1, 32, 40, 3)})
    assert tuple(answer.shape) == (2, 8, 3)
