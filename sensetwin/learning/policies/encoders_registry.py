"""Naming one: how a configuration's ``name`` becomes a built block.

A name is registered (`register_encoder`), listed (`encoder_names`), resolved to a builder from the table or from a
``module.path:Attribute`` import (`resolve_encoder`), and then built and checked against the transformer's width
(`build_encoder`). It is separate from the blocks that ship and from the configuration that names one because the
registry is open: the two that ship are in it, and so is whatever a caller registers.
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Callable

from sensetwin.learning.policies.encoders_blocks import ENCODERS
from sensetwin.learning.policies.encoders_config import EncoderCfg
from sensetwin.learning.policies.encoders_contract import EncoderBlock


# ---------------------------------------------------------------------------- naming one


EncoderBuilder = Callable[[EncoderCfg, int], EncoderBlock]
"""What builds a block: ``(config, hidden_dim) -> EncoderBlock``.

Two positional arguments and no more, so that a user's block is written the way the two that ship are. Everything the
block needs to know is on the configuration, including :attr:`EncoderCfg.options`.
"""


def encoder_names() -> tuple[str, ...]:
    """Returns the registered encoder names [-].

    Returns:
        Sorted names; a caller's own registered encoder is in the list with the two that ship.
    """
    return tuple(sorted(ENCODERS))


def register_encoder(name: str, builder: EncoderBuilder, *, replace: bool = False) -> None:
    """Registers a block under a name, so that a configuration can name it.

    Args:
        name: The name a configuration will use. A colon would make it ambiguous with the import-path form.
        builder: What builds the block: ``(config, hidden_dim) -> EncoderBlock``.
        replace: Whether to overwrite a name that is already taken. Off, because a command line that silently shadowed
            ``resnet`` would train something else under the name of what it replaced.

    Raises:
        ValueError: If the name is empty or contains a colon, if a builder is not callable, or if the name is taken and
            ``replace`` is not set.
    """
    if not str(name).strip() or ":" in str(name):
        raise ValueError(
            f"an encoder name is non-empty and has no colon in it; got {name!r}. A block reached by import is named "
            f"'module.path:Attribute' and is not registered"
        )
    if not callable(builder):
        raise ValueError(f"an encoder builder is callable(config, hidden_dim); {name!r} was given {builder!r}")
    if name in ENCODERS and not replace:
        raise ValueError(
            f"{name!r} is already registered as {ENCODERS[name]!r}; pass replace=True to replace it, because a shadowed "
            f"name trains something else than it says"
        )
    ENCODERS[name] = builder


def resolve_encoder(name: str) -> EncoderBuilder:
    """Returns the builder a name refers to: registered, or a user's own by import path.

    Args:
        name: A registered name, or ``module.path:Attribute``.

    Returns:
        The builder.

    Raises:
        ValueError: If the name is neither registered nor importable, naming what is registered and what the import
            path form looks like.
    """
    if name in ENCODERS:
        return ENCODERS[name]
    if ":" not in str(name):
        raise ValueError(
            f"unknown encoder {name!r}; registered: {sorted(ENCODERS)}. A user's own block is named "
            f"'module.path:Attribute', where the attribute is an EncoderBlock subclass or a builder"
        )
    module_name, _, attribute = str(name).partition(":")
    if not module_name or not attribute:
        raise ValueError(f"{name!r} is not 'module.path:Attribute': both halves are needed")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(
            f"{name!r} names the module {module_name!r}, which is not importable: {exc}. The module has to be on this "
            f"process's path (PYTHONPATH, or a directory the tool was run from)"
        ) from exc
    builder = getattr(module, attribute, None)
    if builder is None:
        raise ValueError(f"{name!r} names {attribute!r}, which {module_name!r} does not define")
    if not callable(builder):
        raise ValueError(f"{name!r} names {attribute!r}, which is not callable; a builder is callable(config, hidden_dim)")
    return builder


def build_encoder(config: EncoderCfg, hidden_dim: int, *, load_pretrained: bool = True) -> EncoderBlock:
    """Builds the block a configuration names, checking that it answers what the transformer needs.

    The check is the point of going through here rather than calling a builder directly: a block of the wrong width or
    the wrong channel count produces a model that fails inside the first forward pass, in a matmul, with a message about
    tensors - and a user's own block is exactly the case where that is likely. Both facts are checked against the
    configuration that asked for the block, so the refusal names the two numbers.

    Args:
        config: Which sensed input, which block, which model, and how it is set up.
        hidden_dim: The transformer's width, which is what the tokens have to be [-].
        load_pretrained: Whether a pretrained block may fetch its weights. ``False`` builds the same architecture with
            random ones, which is what a checkpoint load wants: the file carries every weight, so a download would be
            overwritten and an offline evaluation would need the network
            (:func:`policy.checkpoint.load_policy`).

    Returns:
        The block, frozen already if the configuration asked for it.

    Raises:
        ValueError: If the builder is not callable, does not return an :class:`EncoderBlock`, or returns one whose
            declared channel count or output width is not the one it was asked for.
    """
    if int(hidden_dim) < 1:
        raise ValueError(f"the transformer's width is positive; got {hidden_dim}")
    builder = resolve_encoder(str(config.name))
    effective = config if (load_pretrained or not config.pretrained) else replace(config, pretrained=False)
    try:
        block = builder(effective, int(hidden_dim))
    except (TypeError, RuntimeError, OSError) as exc:
        # Three ways a builder fails that are not its own logic and none of which says which block was named: a builder
        # that is not one ("Linear.forward() takes 2 positional arguments"), a pretrained fetch that the network mangled
        # (torchvision reports a bad integrity check as a RuntimeError, timm a hub failure the same way), and an import
        # inside a user's block that is missing a file. All three are usage errors at this point - the run asked for a
        # block that cannot be built - so they are reported as one, with the original text kept.
        raise ValueError(
            f"the encoder {config.name!r} could not be built: {exc}; a builder is callable(config, hidden_dim) and "
            f"returns an EncoderBlock (policy/encoders.py)"
        ) from exc

    if not isinstance(block, EncoderBlock):
        raise ValueError(
            f"the encoder {config.name!r} returned a {type(block).__name__} rather than an EncoderBlock; a user's block "
            f"subclasses policy.encoders.EncoderBlock so that the frames are prepared the one way every block prepares "
            f"them"
        )
    if int(getattr(block, "output_dim", 0)) != int(hidden_dim):
        raise ValueError(
            f"the encoder {config.name!r} emits tokens of width {getattr(block, 'output_dim', None)} and the "
            f"transformer's memory is {hidden_dim} wide; a token of another width is not a token this model can read"
        )
    if int(getattr(block, "channels", 0)) != int(config.in_chans):
        raise ValueError(
            f"the encoder {config.name!r} was configured for {config.in_chans} channel(s) and declares "
            f"{getattr(block, 'channels', None)}; the inputs of one group arrive with one channel count, and a block "
            f"that disagrees with its own entry would read a different number of them"
        )
    if config.frozen:
        block.freeze()
    return block
