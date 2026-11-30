"""The encoder configuration: its stored form, the options it normalises, and a checkpoint load that fetches nothing.

A block is built when a model is built, so the tests here read the configuration itself. The one case that builds a
model is the one whose subject is which build asks for pretrained weights.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACTPolicy  # noqa: E402
from policy.checkpoint import CheckpointIdentity, load_policy, save_checkpoint  # noqa: E402
from policy.encoders import ENCODERS, EncoderBlock, EncoderCfg, build_encoder  # noqa: E402
from policy.normalize import Normalizer  # noqa: E402

from _encoders_scene import _Pooled, _VIT, _tiny_config  # noqa: E402


def _normalizer(observation_dim: int = 4, action_dim: int = 2) -> Normalizer:
    """Returns a normaliser of the identity, which is all a shape test needs."""
    return Normalizer(
        torch.zeros(observation_dim), torch.ones(observation_dim), torch.zeros(action_dim), torch.ones(action_dim)
    )


# ------------------------------------------------------------------ the configuration, and fetching nothing


def test_the_encoder_configuration_round_trips_and_normalises_its_options() -> None:
    """A mapping and its stored form are the same object, or a checkpoint would rebuild a different encoder."""
    config = EncoderCfg(
        source="wrist", name="timm", model=_VIT, pretrained=True, frozen=True, options={"b": 1, "a": 2}
    )
    assert config.option_map() == {"a": 2, "b": 1}, "options are stored in one order so that two configs compare equal"
    assert config.describe() == f"timm:{_VIT}[pretrained, frozen]"
    payload = config.to_dict()
    assert payload["options"] == {"a": 2, "b": 1} and payload["in_chans"] == 3 and payload["resize"] is True
    assert EncoderCfg.from_dict(payload) == config
    assert EncoderCfg.from_dict(EncoderCfg(source="wrist").to_dict()) == EncoderCfg(source="wrist")


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"source": ""}, "names that input"),
        ({"name": ""}, "names its block"),
        ({"in_chans": 0}, "at least one channel"),
        ({"options": {"": 1}}, "needs a name"),
    ],
)
def test_a_configuration_that_cannot_mean_anything_is_refused(overrides: dict[str, object], fragment: str) -> None:
    """Each is answerable from the configuration alone, before a model is built and long before a dataset is read."""
    with pytest.raises(ValueError) as error:
        EncoderCfg(**{"source": "wrist", **overrides})  # type: ignore[arg-type]
    assert fragment in str(error.value), str(error.value)


def test_pretrained_weights_are_fetched_once_and_a_checkpoint_load_fetches_none(monkeypatch, tmp_path) -> None:
    """What a block was asked for, recorded: a build wants the weights, a load must not go and get them.

    The file carries every weight the pretrained body ended up with, so fetching them again would be a download that is
    immediately overwritten — and an evaluation of an already-trained policy would depend on the hub being reachable.
    """
    seen: list[bool] = []

    def builder(config: EncoderCfg, hidden_dim: int) -> EncoderBlock:
        """Records whether it was asked for pretrained weights, and builds the test's own block."""
        seen.append(bool(config.pretrained))
        return _Pooled(config, hidden_dim)

    monkeypatch.setitem(ENCODERS, "probe", builder)
    config = EncoderCfg(source="wrist", name="probe", model="test", pretrained=True)
    build_encoder(config, 8)
    build_encoder(config, 8, load_pretrained=False)
    assert seen == [True, False], "the second build is the one a checkpoint load does"

    model = ACTPolicy(
        _tiny_config(cameras=("wrist",), encoders=(config,)),
        _normalizer(),
        groups=("policy",),
    )
    assert seen == [True, False, True], "building a model to train does fetch them"
    path = save_checkpoint(
        tmp_path / "policy.pt", model, identity=CheckpointIdentity(groups=("policy",), cameras=("wrist",))
    )
    loaded = load_policy(path)
    assert seen == [True, False, True, False], "and loading one does not"
    assert loaded.cameras == ("wrist",)
