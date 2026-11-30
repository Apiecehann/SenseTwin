"""The encoder tier: the two blocks that ship, a user's own, and the checks between them.

**Why this file exists.** `policy/encoders.py` is the seam a run uses to say *how* a camera's frames are read, and every
way it can be wrong produces a model that is built, trains and answers chunks of the right shape: a block that emits
tokens of the wrong width fails in a matmul three layers down, a block whose statistics are not its weights' trains
anyway, a block named as an import path is only reachable if the import happens at all, and a camera read through
another camera's encoder is a tensor that fits and a picture that means something else. So the properties below are
arithmetic wherever they can be — the token count of a model whose patch grid is known, the statistics a `timm` model
declares for itself, the trainable parameter count of a frozen block — and the two facts that are measured rather than
argued are that `timm`'s own `resnet18` and its `vit_tiny_patch16_224` declare **different** input statistics, and that a
checkpoint load builds its encoders **without** fetching pretrained weights.

**What a user's own block is exercised as.** A module written into `tmp_path` and reached by `module.path:Attribute`,
because that is the path a user actually takes and an in-repo subclass would exercise the registry and not the import.
The module also carries the blocks that should be *refused* — one that is not an `EncoderBlock`, one of the wrong width,
one of the wrong channel count, one that does not say how to freeze itself — so each refusal names what it found.

The `timm` tests build real models with `pretrained=False` (no download) and one with `pretrained=True` only where the
point is the weights themselves; every frame they use is synthetic, so nothing here depends on a dataset.

**This file is the memory each camera fills; the rest of the tier is beside it.** Naming an encoder and a
user's own block is `test_encoders_registry.py`, the two blocks that ship are `test_encoders_blocks.py`, the
configuration and the checkpoint fetch are `test_encoders_config.py`, and the helpers all four are built from are
`_encoders_scene.py`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACT  # noqa: E402
from policy.encoders import (  # noqa: E402
    CAMERA_GROUP,
    ENCODERS,
    EncoderCfg,
    SensorsCfg,
    sensed_arrays,
)

from _encoders_scene import _Pooled, _tiny_config  # noqa: E402


# ------------------------------------------------------------------ the memory each camera fills


def test_each_camera_is_read_through_its_own_encoder_and_the_memory_counts_are_per_camera(monkeypatch) -> None:
    """One encoder per camera, in the camera axis' order, and the cells they emit need not be equal.

    A ResNet at one resolution and a ViT at another emit different numbers of tokens, so the attention split is read
    against the counts the encoders produced — an equal division would either refuse a perfectly good model or, worse,
    attribute the second camera's tokens to the first.
    """
    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _tiny_config(
        cameras=("wrist", "scene"),
        encoders=(EncoderCfg(source="wrist", name="probe", model="test", options={"tokens": 5}),),
    )
    assert config.encoder_summary() == ("wrist=probe:test", "scene=resnet:resnet18")
    assert config.sensors.channels(CAMERA_GROUP) == 3
    model = ACT(config).eval()
    assert model._token_counts == (), "nothing has been read yet"
    assert model.attention_groups() == ("latent", "observation", "camera:wrist", "camera:scene")
    assert [type(block).__name__ for block in model.encoders] == ["_Pooled", "ResNetEncoder"]

    model.capture_attention = True
    torch.manual_seed(0)
    # 64x64 frames: the default ResNet reads them at a stride of 32, which is a 2x2 feature map — four cells — against
    # the first camera's five, so the two groups are different sizes on purpose.
    frames = torch.rand(2, 2, 64, 64, 3)
    with torch.no_grad():
        prediction, _, _ = model(torch.zeros(2, config.observation_dim), sensed={CAMERA_GROUP: frames})
    assert tuple(prediction.shape) == (config.decoder_layers, 2, config.chunk_size, config.action_dim)
    assert model._token_counts == (5, 4)

    shares = model.attention_shares()
    assert shares is not None and list(shares) == list(model.attention_groups())
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-4)
    # The arithmetic the split is: two single tokens, then the first camera's five cells, then the second's four.
    weights = model.transformer.decoder.cross_attention()
    assert weights is not None
    per_token = weights.float().mean(dim=(0, 1, 2))
    assert shares["latent"] == pytest.approx(float(per_token[0]))
    assert shares["observation"] == pytest.approx(float(per_token[1]))
    assert shares["camera:wrist"] == pytest.approx(float(per_token[2:7].sum()))
    assert shares["camera:scene"] == pytest.approx(float(per_token[7:11].sum()))
    assert model._token_grids == (None, (2, 2)), (
        "the pooled block emits a sequence and the ResNet a 2x2 map of a 64x64 frame: one has a grid and one has not"
    )


def test_a_cameras_attention_is_a_map_only_where_its_tokens_are_a_grid() -> None:
    """A share per sensor is one number; a map per sensor needs the shape the cells were flattened from.

    The two ResNet cameras are the ordinary case, and the map has to add up to exactly what the shares already say —
    which is the property that makes it a *map* of the same attention rather than a second reading of it.
    """
    config = _tiny_config(cameras=("wrist", "scene"))
    model = ACT(config).eval()
    assert model.camera_attention() is None, "a model nobody asked keeps nothing to lay on a picture"

    model.capture_attention = True
    torch.manual_seed(3)
    frames = torch.rand(2, 2, 64, 64, 3)
    with torch.no_grad():
        model(torch.zeros(2, config.observation_dim), sensed={CAMERA_GROUP: frames})
    maps = model.camera_attention()
    assert maps is not None
    assert model._token_grids == ((2, 2), (2, 2)), "a stride-32 map of a 64x64 frame is two by two cells"
    assert [tuple(mapping.shape) for mapping in maps] == [(2, 2, 2), (2, 2, 2)], (
        "one map per camera, over its own cells, keeping the batch"
    )
    shares = model.attention_shares()
    assert shares is not None
    # The two are the same attention counted two ways: `attention_shares` is one split of the whole batch, and a map
    # keeps the batch axis, so two environments make the maps sum to twice the batch-mean share.
    assert float(maps[0].sum()) == pytest.approx(2.0 * shares["camera:wrist"], abs=1e-5)
    assert float(maps[1].sum()) == pytest.approx(2.0 * shares["camera:scene"], abs=1e-5)
    assert not torch.allclose(maps[0][0], maps[0][1]), "and the two environments' maps are their own"


def test_a_camera_whose_tokens_are_a_sequence_has_no_attention_map(monkeypatch) -> None:
    """A transformer's cells are its patches in the model's own order, so there is no grid to put a weight back on."""
    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _tiny_config(
        cameras=("wrist", "scene"),
        encoders=(EncoderCfg(source="wrist", name="probe", model="test", options={"tokens": 5}),),
    )
    model = ACT(config).eval()
    model.capture_attention = True
    frames = torch.rand(1, 2, 64, 64, 3)
    with torch.no_grad():
        model(torch.zeros(1, config.observation_dim), sensed={CAMERA_GROUP: frames})
    assert model._token_grids == (None, (2, 2))
    with pytest.raises(ValueError, match="token sequence rather than a feature map"):
        model.camera_attention()


def test_the_memory_of_a_model_that_has_not_run_has_no_map_to_read() -> None:
    """The map is read off the last forward pass, so a model that has not run has none — and ``None`` is a statement.

    The same answer ``attention_shares`` gives before a forward pass: a model nobody has asked anything has no attention
    to describe, which is different from a model whose attention has nowhere to be laid out.
    """
    model = ACT(_tiny_config(cameras=("wrist",))).eval()
    model.capture_attention = True
    assert model.camera_attention() is None


def test_a_camera_that_names_no_encoder_is_read_through_the_default(monkeypatch) -> None:
    """The shorthand and the explicit form are the same list, one camera at a time."""
    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _tiny_config(
        cameras=("wrist", "scene"),
        backbone="resnet34",
        pretrained=True,
        encoders=(
            EncoderCfg(source="wrist", name="probe", model="test", options={"tokens": 3}),
            EncoderCfg(source="scene", name="resnet", model="resnet50", pretrained=False),
        ),
    )
    effective = config.effective_encoders()
    assert [entry.source for entry in effective] == ["wrist", "scene"]
    assert effective[0].name == "probe" and effective[0].model == "test"
    assert effective[1].name == "resnet" and effective[1].model == "resnet50" and not effective[1].pretrained

    fallback = _tiny_config(cameras=("wrist", "scene"), backbone="resnet34", pretrained=True)
    entries = fallback.effective_encoders()
    assert [(entry.name, entry.model, entry.pretrained) for entry in entries] == [
        ("resnet", "resnet34", True),
        ("resnet", "resnet34", True),
    ]


def test_the_sensor_side_of_a_model_is_one_object_that_a_second_model_can_hold() -> None:
    """Which inputs a model reads, and what reads each one, is ``SensorsCfg`` — not ACT's four fields.

    The facts are the same for every model that reads a sensed array, and so are the rules that check them (three
    channels per pixel in the camera group, a backbone this tier implements, one encoder per input). A model states them
    by holding one of these, so the checks are written once: the assertion below is that a sensor side built on its own
    refuses what ACT's configuration refuses, with no model in the way.
    """
    with pytest.raises(ValueError, match="unknown backbone"):
        SensorsCfg(cameras=("wrist",), backbone="resnet199")
    with pytest.raises(ValueError, match="two encoders"):
        SensorsCfg(
            cameras=("wrist",),
            encoders=(EncoderCfg(source="wrist", model="resnet18"), EncoderCfg(source="wrist", model="resnet34")),
        )
    with pytest.raises(ValueError, match="no backbone to load"):
        SensorsCfg(pretrained=True)

    sensors = SensorsCfg(cameras=("scene", "wrist"), backbone="resnet34")
    assert sensors.has_sensors and sensors.channels(CAMERA_GROUP) == 3
    assert sensors.encoder_summary() == ("scene=resnet:resnet34", "wrist=resnet:resnet34")
    assert SensorsCfg.from_dict(sensors.to_dict()) == sensors
    assert not SensorsCfg().has_sensors and SensorsCfg().channels(CAMERA_GROUP) == 0


def test_a_sensed_input_of_another_group_is_an_entry_and_not_a_second_path(monkeypatch) -> None:
    """A second kind of sensor is a configuration entry: it names its group, its own channel count and its own block.

    A tactile pad is the case this seam exists for, and it is exercised with a block written here rather than with a
    camera: **eight** channels in a group the camera rules say nothing about, read through a builder registered for the
    test, with the camera group still read by the default ResNet. What the tier owes the second group is that nothing
    about it is special — the camera's three channels are the camera group's rule, not this tier's — and what the input
    check owes it is that a group arrives whole: one array per group, with that group's inputs on the second axis.
    """
    field = EncoderCfg(source="pad", group="tactile", name="probe", model="test", in_chans=8)
    sensors = SensorsCfg(cameras=("wrist",), encoders=(field,))
    assert sensors.sensor_groups() == (CAMERA_GROUP, "tactile")
    assert sensors.channels("tactile") == 8 and sensors.channels(CAMERA_GROUP) == 3
    assert [entry.group for entry in sensors.effective_encoders()] == [CAMERA_GROUP, "tactile"]
    assert sensors.encoder_summary() == ("wrist=resnet:resnet18", "tactile:pad=probe:test[8ch]")

    arrays = sensed_arrays(
        {CAMERA_GROUP: torch.zeros(2, 1, 6, 6, 3), "tactile": torch.zeros(2, 1, 4, 4, 8)},
        sensors,
        batch=2,
        named="this model",
    )
    assert sorted(arrays) == [CAMERA_GROUP, "tactile"]
    with pytest.raises(ValueError, match="tactile"):
        # The pad's own channel count is the load-bearing half: another group's number is not this tier's to assume.
        sensed_arrays(
            {CAMERA_GROUP: torch.zeros(2, 1, 6, 6, 3), "tactile": torch.zeros(2, 1, 4, 4, 3)},
            sensors,
            batch=2,
            named="this model",
        )
    with pytest.raises(ValueError, match="none was handed over"):
        sensed_arrays({CAMERA_GROUP: torch.zeros(2, 1, 6, 6, 3)}, sensors, batch=2, named="this model")
    with pytest.raises(ValueError, match="does not read"):
        sensed_arrays(
            {CAMERA_GROUP: torch.zeros(2, 1, 6, 6, 3), "tactile": torch.zeros(2, 1, 4, 4, 8), "depth": torch.zeros(2)},
            sensors,
            batch=2,
            named="this model",
        )
    with pytest.raises(ValueError, match="one channel count"):
        # Within one group the counts have to agree: its inputs are one tensor, so two counts are two shapes.
        SensorsCfg(
            cameras=("wrist", "scene"),
            encoders=(EncoderCfg(source="wrist", in_chans=3), EncoderCfg(source="scene", in_chans=1)),
        )

    # And a model built on it reads both groups: the memory is one group per input, in the sensor side's own order.
    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _tiny_config(cameras=("wrist",), encoders=(field,))
    model = ACT(config).eval()
    assert config.sensors.sensor_groups() == (CAMERA_GROUP, "tactile")
    assert config.sensors.channels("tactile") == 8
    assert model.attention_groups() == ("latent", "observation", "camera:wrist", "tactile:pad")
    torch.manual_seed(0)
    with torch.no_grad():
        prediction, _, _ = model(
            torch.zeros(2, config.observation_dim),
            sensed={CAMERA_GROUP: torch.rand(2, 1, 64, 64, 3), "tactile": torch.rand(2, 1, 8, 8, 8)},
        )
    assert tuple(prediction.shape) == (config.decoder_layers, 2, config.chunk_size, config.action_dim)
    assert model._token_counts == (4, 2), "four cells of the camera's 2x2 map, and the block's own two tokens"
