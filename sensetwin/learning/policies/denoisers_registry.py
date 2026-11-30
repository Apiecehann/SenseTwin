"""Naming one: how a configuration's ``name`` becomes a built block.

A name is registered (``register_denoiser``), listed (``denoiser_names``), resolved to a builder from the table or a
``module.path:Attribute`` import (``resolve_denoiser``), and built and checked against the model (``build_denoiser``).
It is separate from the blocks because the registry is open: whatever a caller registers is in it.
"""

from __future__ import annotations

import importlib
from typing import Callable

from sensetwin.learning.policies.denoisers_blocks import DENOISERS
from sensetwin.learning.policies.denoisers_config import DenoiserCfg
from sensetwin.learning.policies.denoisers_contract import Denoiser


# ---------------------------------------------------------------------------- naming one


DenoiserBuilder = Callable[[DenoiserCfg, int, int, int], Denoiser]
"""What builds a block: ``(config, action_dim, chunk_size, condition_dim) -> Denoiser``.

Four positional arguments and no more, so that a user's block is written the way the two that ship are. Everything else
the block needs to know is on the configuration, including :attr:`DenoiserCfg.options`.
"""


def denoiser_names() -> tuple[str, ...]:
    """Returns the registered denoiser names [-].

    Returns:
        Sorted names; a caller's own registered denoiser is in the list with the two that ship.
    """
    return tuple(sorted(DENOISERS))


def register_denoiser(name: str, builder: DenoiserBuilder, *, replace: bool = False) -> None:
    """Registers a block under a name, so that a configuration can name it.

    Args:
        name: The name a configuration will use. A colon would make it ambiguous with the import-path form.
        builder: What builds the block: ``(config, action_dim, chunk_size, condition_dim) -> Denoiser``.
        replace: Whether to overwrite a name that is already taken. Off, because a command line that silently shadowed
            ``unet`` would train something else under the name of what it replaced.

    Raises:
        ValueError: If the name is empty or contains a colon, if a builder is not callable, or if the name is taken and
            ``replace`` is not set.
    """
    if not str(name).strip() or ":" in str(name):
        raise ValueError(
            f"a denoiser name is non-empty and has no colon in it; got {name!r}. A block reached by import is named "
            f"'module.path:Attribute' and is not registered"
        )
    if not callable(builder):
        raise ValueError(
            f"a denoiser builder is callable(config, action_dim, chunk_size, condition_dim); {name!r} was given "
            f"{builder!r}"
        )
    if name in DENOISERS and not replace:
        raise ValueError(
            f"{name!r} is already registered as {DENOISERS[name]!r}; pass replace=True to replace it, because a shadowed "
            f"name trains something else than it says"
        )
    DENOISERS[name] = builder


def resolve_denoiser(name: str) -> DenoiserBuilder:
    """Returns the builder a name refers to: registered, or a user's own by import path.

    Args:
        name: A registered name, or ``module.path:Attribute``.

    Returns:
        The builder.

    Raises:
        ValueError: If the name is neither registered nor importable, naming what is registered and what the import path
            form looks like.
    """
    if name in DENOISERS:
        return DENOISERS[name]
    if ":" not in str(name):
        raise ValueError(
            f"unknown denoiser {name!r}; registered: {sorted(DENOISERS)}. A user's own block is named "
            f"'module.path:Attribute', where the attribute is a Denoiser subclass or a builder"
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
        raise ValueError(
            f"{name!r} names {attribute!r}, which is not callable; a builder is callable(config, action_dim, chunk_size, "
            f"condition_dim)"
        )
    return builder


def build_denoiser(config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> Denoiser:
    """Builds the block a configuration names, checking that it answers in the shape the model hands it.

    The check is the point of going through here rather than calling a builder directly: a block of the wrong width
    produces a model that fails inside the first forward pass, in a matmul, with a message about tensors — and a user's own
    block is exactly the case where that is likely. Both facts are checked against the configuration that asked for the
    block, so the refusal names the two numbers.

    Args:
        config: Which block, and its shape.
        action_dim: Action channels a chunk has [-].
        chunk_size: Horizon the block mixes over [-].
        condition_dim: Width of the vector every block is conditioned on [-].

    Returns:
        The block.

    Raises:
        ValueError: If the builder is not callable, does not return a :class:`Denoiser`, or returns one whose declared
            width or depth is not the one it was configured with.
    """
    for name, value in (("action_dim", action_dim), ("chunk_size", chunk_size), ("condition_dim", condition_dim)):
        if int(value) < 1:
            raise ValueError(f"a denoiser is built for a positive {name}; got {value}")
    builder = resolve_denoiser(str(config.name))
    try:
        block = builder(config, int(action_dim), int(chunk_size), int(condition_dim))
    except (TypeError, RuntimeError, OSError) as exc:
        # Ways a builder fails that are not its own logic and none of which says which block was named: a builder that is
        # not one, and an import inside a user's block that is missing a file. Both are usage errors at this point - the
        # run asked for a block that cannot be built - so they are reported as one, with the original text kept.
        raise ValueError(
            f"the denoiser {config.name!r} could not be built: {exc}; a builder is callable(config, action_dim, "
            f"chunk_size, condition_dim) and returns a Denoiser (policy/denoisers.py)"
        ) from exc
    if not isinstance(block, Denoiser):
        raise ValueError(
            f"the denoiser {config.name!r} returned a {type(block).__name__} rather than a Denoiser; a user's block "
            f"subclasses policy.denoisers.Denoiser so that the model can hand it a chunk and a condition and read the "
            f"noise back"
        )
    if int(getattr(block, "width", 0)) != int(config.width):
        raise ValueError(
            f"the denoiser {config.name!r} computes at width {getattr(block, 'width', None)} and its configuration "
            f"states {int(config.width)}; the condition vector is built at the configuration's width, so a block of "
            f"another one would read a condition of the wrong size"
        )
    if int(getattr(block, "depth", 0)) != int(config.depth):
        raise ValueError(
            f"the denoiser {config.name!r} is {getattr(block, 'depth', None)} deep and its configuration states "
            f"{int(config.depth)}; a run that stated a depth has to be handed the block it asked for, or the number it "
            f"records is for a network nobody built"
        )
    return block
