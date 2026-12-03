"""The command line of ``tools/train_task.py``: the flags a model owns, and the statements refused.

The vocabulary is here because ``--help`` and the refusals read the same lists: a run that stated a setting
the model it is building has no home for is refused by name rather than ignored. The stages of the tool's ``main``
that resolve what the command line said live beside it: which flags were actually used, which model is being
trained, and whether the budget fits anything at all.
"""

from __future__ import annotations

import argparse
import sys

from sensetwin.config.settings import ConfigFileError
from sensetwin.learning.policies import ModelConfigFile, read_model_config


DEFAULT_CHUNK = 0
"""``--chunk``'s default, meaning "the dataset's own coding chunk" rather than a number."""

DEFAULT_EPOCHS = 100
"""``--epochs``'s default: what a run trains for when neither budget is stated [-]. A step budget is stated with
``--steps`` instead, and is the budget that makes two datasets comparable (see :func:`budget_epochs`)."""

MODEL_WIDTHS: dict[str, int] = {"act": 512, "dp": 256, "dp3": 256, "ode": 256, "vla_wam": 256}
"""``--hidden-dim``'s default per model [-]: ACT's transformer width and Diffusion Policy's denoiser width.

The two published configurations do not share a width, so the flag's default is the model's own rather than one number
that is wrong for one of them. For Diffusion Policy the width is the denoiser's own: the U-Net's first level, whose
deeper levels are its doubles, or a transformer denoiser's token width. ``--help`` says both, and a run that states the
flag overrides either.
"""

ACT_FLAGS: tuple[str, ...] = (
    "--dim-feedforward",
    "--enc-layers",
    "--dec-layers",
    "--nheads",
    "--latent-dim",
    "--dropout",
    "--kl-weight",
)
"""The flags that configure ACT's transformer and nothing else [-]; refused by name when another model is being trained.

``--nheads`` is the one overlap: attention heads are ACT's *and* a transformer denoiser's, so the refusal for it is made
against the denoiser rather than against the model word, and :data:`ATTENTION_FLAGS` is how that exception is written.
"""

ATTENTION_FLAGS: tuple[str, ...] = ("--nheads",)
"""The flags that configure attention heads, wherever a run has any [-].

A property of the network being built rather than of the model word: ACT's transformer reads them and so does a transformer
denoiser, while a convolutional denoiser has no head to give them to - so ``--model dp --nheads 4`` is refused by name
unless the run also states ``--denoiser vit``.
"""

DP_FLAGS: tuple[str, ...] = ("--denoiser", "--diffusion-steps", "--diffusion-inference-steps", "--diffusion-schedule")
"""The flags that configure Diffusion Policy and nothing else [-]; refused by name when ACT is being trained."""

MODEL_FLAGS: tuple[str, ...] = (
    "--model",
    "--chunk",
    "--hidden-dim",
    "--dim-feedforward",
    "--enc-layers",
    "--dec-layers",
    "--nheads",
    "--latent-dim",
    "--dropout",
    "--kl-weight",
    "--denoiser",
    "--diffusion-steps",
    "--diffusion-inference-steps",
    "--diffusion-schedule",
)
"""The flags that state **the model**: which one, and its shape [-].

A run states a model one way or the other. ``--model-config`` is the other way, and a run that named a file and then
stated one of these would be a run that cannot agree with itself about what it is training — so the two are refused
rather than merged. The model's *sensor side* is not here because it has no flag at all: which cameras the model reads
and what reads each one is that file's ``sensors:`` block, and a run with no file trains a model with no sensed input
(:mod:`policy.config_file`)."""


def _flags_given(argv: list[str] | None) -> set[str]:
    """Returns the long options a command line actually used.

    A flag's *presence* is not something ``argparse`` hands back: a namespace holds the default of every flag nobody
    wrote, so "did this run state ``--nheads``?" cannot be read off it. The command line can answer it, and that is what
    lets one model's settings be refused under the other rather than silently dropped.

    Args:
        argv: The arguments, as passed to :func:`main`; ``None`` means ``sys.argv[1:]``.

    Returns:
        Every ``--flag`` that appeared, with ``--flag=value`` reduced to ``--flag``.
    """
    words = sys.argv[1:] if argv is None else list(argv)
    return {word.split("=", 1)[0] for word in words if word.startswith("--")}


def refuse_budget(args: argparse.Namespace) -> int | None:
    if args.epochs is not None and args.epochs < 1:
        print("--epochs must be positive", file=sys.stderr)
        return 3
    if args.steps is not None and args.steps < 1:
        print("--steps must be positive", file=sys.stderr)
        return 3
    return None


def resolve_model(
    argv: list[str] | None,
    args: argparse.Namespace,
) -> tuple[str, ModelConfigFile | None] | int:
    given = _flags_given(argv)
    model_file = _read_model_file(args, given)
    if isinstance(model_file, int):
        return model_file
    return _resolve_named_model(model_file, args, given)


def _resolve_named_model(
    model_file: ModelConfigFile | None,
    args: argparse.Namespace,
    given: set[str],
) -> tuple[str, ModelConfigFile | None] | int:
    model = _model_word(model_file, args)
    if model == "pi05":
        return _refuse_pi05_training()
    if _refuse_foreign_flags(model, str(args.denoiser), given):
        return 3
    return model, model_file


def _model_word(
    model_file: ModelConfigFile | None,
    args: argparse.Namespace,
) -> str:
    if model_file is not None:
        return model_file.model
    return str(args.model)


def _read_model_file(
    args: argparse.Namespace,
    given: set[str],
) -> ModelConfigFile | int | None:
    if args.model_config is None:
        return None
    clash = sorted(given & set(MODEL_FLAGS))
    if clash:
        return _refuse_model_file_clash(args, clash)
    return _load_model_file(args)


def _refuse_model_file_clash(
    args: argparse.Namespace,
    clash: list[str],
) -> int:
    print(
        f"--model-config {args.model_config} states the model, and "
        f"{clash} state{_plural(clash)} it too; a run that cannot agree "
        "with itself about what it is training is refused rather than "
        "ordered",
        file=sys.stderr,
    )
    return 3


def _load_model_file(args: argparse.Namespace) -> ModelConfigFile | int:
    try:
        model_file = read_model_config(args.model_config)
    except ConfigFileError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    print(f"[train] model file {model_file.path} -> {model_file.model}")
    return model_file


def _refuse_pi05_training() -> int:
    print(
        "--model pi05: Pi0.5 is served through an external OpenPI "
        "server and is not trained locally; use "
        "scripts/eval.py --policy-config <file> or "
        "scripts/deploy_real.py --policy-config <file>",
        file=sys.stderr,
    )
    return 3


def _refuse_foreign_flags(
    model: str,
    denoiser: str,
    given: set[str],
) -> bool:
    stray = sorted(given & _foreign_owners(model, denoiser))
    if not stray:
        return False
    owner = "ACT" if model != "act" else "Diffusion Policy"
    print(
        f"--model {model}: {stray} configure{_plural(stray)} {owner}, "
        "which this run is not training; a setting that would never "
        "land is refused rather than ignored, and the other model's "
        "settings are the ones its own flags name",
        file=sys.stderr,
    )
    return True


def _plural(values: list[str]) -> str:
    if len(values) == 1:
        return "s"
    return ""


def _foreign_owners(model: str, denoiser: str) -> set[str]:
    owners = {
        "act": set(DP_FLAGS),
        "dp": set(ACT_FLAGS),
        "dp3": set(ACT_FLAGS),
        "ode": set(ACT_FLAGS)
        | {
            "--diffusion-steps",
            "--diffusion-inference-steps",
            "--diffusion-schedule",
        },
        "vla_wam": set(DP_FLAGS)
        | {
            "--dim-feedforward",
            "--enc-layers",
            "--dec-layers",
            "--latent-dim",
            "--kl-weight",
        },
    }[model]
    if model in ("dp", "dp3", "ode") and denoiser != "unet":
        owners.difference_update(ATTENTION_FLAGS)
    return owners
