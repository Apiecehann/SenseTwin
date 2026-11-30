"""Which models this repository has, and what a stored one is rebuilt from.

A model is named by a **word** and not by a path, and the word is in a checkpoint: ``"act"``, ``"dp"``, and ``"pi05"``
for the model this study is *for* and has not written. That is what makes an old file readable by a new repository and a
new file readable by an old one - the file says which architecture its tensors belong to, and
:func:`policy.checkpoint.load_policy` builds that one rather than the one that existed when the format was written.

Three statements, in one place because they are one decision:

* :data:`MODEL_POLICIES` is the vocabulary. A name nothing builds is still declared, and
  :func:`build_model` refuses it *by name* rather than returning a stand-in: a stand-in for a named model steps, logs,
  and every number it produces is attributed to a model that was never run.
* :data:`MODEL_BUILDERS` is the word to the class that implements it, and :data:`MODEL_CONFIGS` the word to the
  configuration that class is built from. A model declares its own name (:attr:`policy.base.ModelPolicyBase.MODEL_NAME`),
  and a test asserts that the three agree in both directions - a builder for a name nobody declared is a model nobody
  asked for, and a declared name with no configuration cannot be loaded from a file.
* :func:`model_name` is the reverse lookup, for the writer: a policy that declares no name is refused rather than
  written into a file whose loader would then have to guess.
"""

from __future__ import annotations

from typing import Any, Callable

from sensetwin.learning.policies.act import ACTConfig, ACTPolicy
from sensetwin.learning.policies.diffusion import DiffusionConfig, DiffusionPolicy
from sensetwin.learning.policies.interfaces import ModelPolicy

__all__ = [
    "MODEL_BUILDERS",
    "MODEL_CONFIGS",
    "MODEL_POLICIES",
    "Policy",
    "build_model",
    "model_diagnostics",
    "model_name",
]

Policy = ACTPolicy | DiffusionPolicy
"""A model this repository can build and run [-]. ``pi05`` is declared and is not one of them."""

MODEL_POLICIES: tuple[str, ...] = ("act", "dp", "pi05")
"""Model policies this study is for: ``act`` (action chunking with a transformer), ``dp`` (Diffusion Policy) and
``pi05`` (a VLA) [-].

``act`` and ``dp`` are built (:class:`~policy.act.ACTPolicy`, :class:`~policy.diffusion.DiffusionPolicy`). ``pi05`` is
not, and the name is here so that a checkpoint's identity is a word rather than a path, and so that
:func:`build_model` has something to refuse *by name*.
"""

MODEL_BUILDERS: dict[str, Callable[..., ModelPolicy]] = {"act": ACTPolicy, "dp": DiffusionPolicy}
"""Name to constructor, for the models that exist [-]. A test keeps it a subset of :data:`MODEL_POLICIES`."""

MODEL_CONFIGS: dict[str, type[Any]] = {"act": ACTConfig, "dp": DiffusionConfig}
"""Name to the configuration type that class is built from [-]. A stored configuration is read back with its own
``from_dict``, keyed by the word in the file."""


def build_model(name: str, **kwargs: Any) -> ModelPolicy:
    """Builds a model policy by name.

    Args:
        name: One of :data:`MODEL_POLICIES` with a builder in :data:`MODEL_BUILDERS`.
        **kwargs: Forwarded to the builder; ``config`` and ``normalizer`` are required.

    Returns:
        The model object, not yet reset and not yet wrapped in a controller.

    Raises:
        NotImplementedError: If ``name`` is a declared model policy that nothing builds yet.
        ValueError: If the name is not a model policy at all.
    """
    builder = MODEL_BUILDERS.get(name)
    if builder is not None:
        return builder(**kwargs)
    if name in MODEL_POLICIES:
        raise NotImplementedError(
            f"{name!r} is a declared model policy and nothing builds it yet; built: {sorted(MODEL_BUILDERS) or 'none'}"
        )
    raise ValueError(f"unknown model policy {name!r}; expected one of {MODEL_POLICIES}")


def model_diagnostics(name: str) -> tuple[str, ...]:
    """Returns the diagnostics the model a checkpoint names can answer.

    The class attribute and not an instance's: a model that has not been built yet already says whether it keeps anything
    an analysis can read (`policy.base.ModelPolicyBase.DIAGNOSTICS`), which is what lets a run decide *before* loading a
    checkpoint whether its default diagnostics include one the model cannot produce.

    Args:
        name: A name in :data:`MODEL_BUILDERS`.

    Returns:
        The diagnostic names, empty for a model that answers none.

    Raises:
        ValueError: If the name is not a model this repository builds, naming the ones it does.
    """
    builder = MODEL_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown model policy {name!r}; expected one of {sorted(MODEL_BUILDERS)}")
    return tuple(str(entry) for entry in getattr(builder, "DIAGNOSTICS", ()))


def model_name(policy: Any) -> str:
    """Returns the name a model is built and stored under.

    Args:
        policy: A model policy.

    Returns:
        Its :attr:`~policy.base.ModelPolicyBase.MODEL_NAME`.

    Raises:
        ValueError: If it declares none, naming the names that exist. A checkpoint's ``model`` field is what a loader
            dispatches on, so a policy without one cannot be written into a file that means anything - and guessing
            "act" for anything unpainted is exactly the mistake the field exists to prevent.
    """
    name = str(getattr(policy, "MODEL_NAME", ""))
    if not name:
        raise ValueError(
            f"{type(policy).__name__} declares no MODEL_NAME and this repository writes checkpoints by name; the models "
            f"are {sorted(MODEL_BUILDERS)}"
        )
    return name
