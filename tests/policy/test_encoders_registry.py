"""Naming an encoder: the two names that ship, the registry's refusals, and a block reached by its import path.

A user's block is a module written into `tmp_path` and reached by `module.path:Attribute`. That is the path a user
takes, so the import is exercised rather than an in-repo subclass that would exercise the registry only.
"""

from __future__ import annotations

import sys
import textwrap

import pytest

from policy.encoders import (
    ENCODERS,
    EncoderBlock,
    EncoderCfg,
    ResNetEncoder,
    TimmEncoder,
    build_encoder,
    encoder_names,
    register_encoder,
    resolve_encoder,
)

from _encoders_scene import _Pooled, _frames


# ------------------------------------------------------------------ the registry, and a user's own block


_USER_MODULE = '''
"""The blocks a test reaches by import, including the ones that should be refused."""

from torch import nn

from policy.encoders import EncoderBlock, EncoderOutput


class Pooled(EncoderBlock):
    """A block that says everything the tier asks for, and emits one token."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        self.channels = config.in_chans
        self.output_dim = hidden_dim
        self.mean = (0.25, 0.25, 0.25)
        self.std = (0.5, 0.5, 0.5)
        self.input_size = None
        self.project = nn.Linear(config.in_chans, hidden_dim)

    def forward(self, values):
        return EncoderOutput(self.project(values.mean(dim=(2, 3))).unsqueeze(1), None)


class Unfrozen(EncoderBlock):
    """Says everything except how to freeze itself, which is a refusal rather than a silent full freeze."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        self.channels = config.in_chans
        self.output_dim = hidden_dim
        self.mean = (0.5,) * config.in_chans
        self.std = (0.5,) * config.in_chans
        self.input_size = None
        self.project = nn.Linear(config.in_chans, hidden_dim)

    def forward(self, values):
        return EncoderOutput(self.project(values.mean(dim=(2, 3))).unsqueeze(1), None)


class Broken(EncoderBlock):
    """Fails while being built, the way a pretrained fetch or a missing file does."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        raise RuntimeError("the weights are not where they were said to be")

    def forward(self, values):
        raise NotImplementedError


class Wide(EncoderBlock):
    """Emits tokens of its own width rather than the transformer's."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        self.channels = config.in_chans
        self.output_dim = hidden_dim + 1
        self.mean = (0.5,) * config.in_chans
        self.std = (0.5,) * config.in_chans
        self.input_size = None
        self.project = nn.Linear(config.in_chans, hidden_dim)

    def forward(self, values):
        return EncoderOutput(self.project(values.mean(dim=(2, 3))).unsqueeze(1), None)


class Narrow(EncoderBlock):
    """Declares a channel count the frames did not arrive with."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        self.channels = config.in_chans + 1
        self.output_dim = hidden_dim
        self.mean = (0.5,) * config.in_chans
        self.std = (0.5,) * config.in_chans
        self.input_size = None
        self.project = nn.Linear(config.in_chans, hidden_dim)

    def forward(self, values):
        return EncoderOutput(self.project(values.mean(dim=(2, 3))).unsqueeze(1), None)


Wrong = nn.Linear(3, 3)
"""A callable that is not an EncoderBlock at all, so calling it as a builder fails before it can return one."""

NotABuilder = nn.Linear
"""A class that is callable but is not callable(*config*, *hidden_dim*): a builder of the wrong arity."""


def ReturnsALinear(config, hidden_dim):
    """A builder that builds something which is not an EncoderBlock."""
    return nn.Linear(config.in_chans, hidden_dim)


not_callable = 3
"""A name that is not callable, so it is not a builder."""
'''


@pytest.fixture()
def user_module(tmp_path, monkeypatch):
    """Writes a user's module, puts it on the path, and returns its name.

    The import is undone afterwards because a module stays in ``sys.modules`` for the life of the process: a second test
    that wrote a module of the same name would otherwise be handed the first one's classes.
    """
    (tmp_path / "user_encoders.py").write_text(textwrap.dedent(_USER_MODULE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield "user_encoders"
    finally:
        sys.modules.pop("user_encoders", None)


def test_the_two_blocks_that_ship_are_registered_under_their_names() -> None:
    """``resnet`` and ``timm`` are the names a configuration and a command line use."""
    assert {"resnet", "timm"} <= set(encoder_names())
    assert ENCODERS["resnet"] is ResNetEncoder and ENCODERS["timm"] is TimmEncoder


def test_registering_a_name_refuses_to_shadow_one_and_needs_a_callable() -> None:
    """A name that quietly replaced ``resnet`` would train something else under the name of what it replaced."""
    with pytest.raises(ValueError, match="already registered"):
        register_encoder("resnet", ResNetEncoder)
    with pytest.raises(ValueError, match="no colon"):
        register_encoder("a:b", ResNetEncoder)
    with pytest.raises(ValueError, match="callable"):
        register_encoder("probe", 3)  # type: ignore[arg-type]
    try:
        register_encoder("probe", _Pooled)
        assert "probe" in encoder_names()
        register_encoder("probe", _Pooled, replace=True)
    finally:
        ENCODERS.pop("probe", None)
    assert "probe" not in encoder_names(), "the test puts the registry back"


def test_a_users_own_block_is_reached_by_its_import_path(user_module: str) -> None:
    """The point of the path form: a block nobody in this repository wrote, built by naming where it lives."""
    config = EncoderCfg(source="wrist", name=f"{user_module}:Pooled", model="anything")
    block = build_encoder(config, 8)
    assert isinstance(block, EncoderBlock) and type(block).__name__ == "Pooled"
    assert (block.channels, block.output_dim) == (3, 8)
    assert block.mean == (0.25, 0.25, 0.25), "the block's own statistics are the ones it declares, not a default"
    prepared = block.prepare(_frames(2, 8, 8))
    assert tuple(prepared.shape) == (2, 3, 8, 8)
    encoded = block(prepared)
    assert tuple(encoded.features.shape) == (2, 1, 8) and encoded.pos is None


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("no_such_module_anywhere:Thing", "names the module"),
        ("user_encoders:Missing", "does not define"),
        ("user_encoders:not_callable", "not callable"),
        ("user_encoders", "unknown encoder"),
        ("user_encoders:", "both halves"),
    ],
)
def test_a_name_that_is_neither_registered_nor_importable_is_refused(user_module: str, name: str, fragment: str) -> None:
    """Each refusal names what it looked for, so a typo in a module path is not a traceback from `importlib`."""
    with pytest.raises(ValueError) as error:
        resolve_encoder(name)
    assert fragment in str(error.value), str(error.value)


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("user_encoders:ReturnsALinear", "rather than an EncoderBlock"),
        ("user_encoders:NotABuilder", "could not be built"),
        ("user_encoders:Broken", "not where they were said to be"),
        ("user_encoders:Wide", "tokens of width"),
        ("user_encoders:Narrow", "declares"),
    ],
)
def test_a_block_that_does_not_answer_what_the_transformer_needs_is_refused(
    user_module: str, name: str, fragment: str
) -> None:
    """A user's block is the case where the width or the channel count is wrong, and both are checked at build time.

    Without the check the model is built, the first forward pass fails inside a matmul or a convolution, and the message
    is about tensors rather than about the block that was configured.
    """
    with pytest.raises(ValueError) as error:
        build_encoder(EncoderCfg(source="wrist", name=name, model="anything"), 8)
    assert fragment in str(error.value), str(error.value)


def test_a_block_that_does_not_say_how_to_freeze_itself_is_refused(user_module: str) -> None:
    """``frozen=True`` is a statement about the pretrained body, so a block that has no answer is told rather than
    silently given a frozen random feature extractor."""
    config = EncoderCfg(source="wrist", name=f"{user_module}:Unfrozen", model="anything", frozen=True)
    with pytest.raises(ValueError, match="does not say how to freeze"):
        build_encoder(config, 8)
