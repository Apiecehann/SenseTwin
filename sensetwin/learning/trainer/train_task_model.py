"""The architecture half of ``tools/train_task.py``: the configuration, the model it builds and the identity.

``build_config`` is the one place a model file and the architecture flags meet, and ``resolve_config`` beside it is
why the two are refused rather than ordered. ``build_policy`` is where that shape becomes weights and where the
identity that says which dataset, columns and cameras they answer for is written; it takes the frames, because three
of an architecture's numbers are the data's.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from sensetwin.sim.deps.settings import ConfigFileError
from sensetwin.learning.export import Dataset
from sensetwin.learning.policies import ACTConfig, CheckpointIdentity, DenoiserCfg, DiffusionConfig, DP3Config, ModelConfigFile, Normalizer, ODEConfig, Samples, VLAWAMConfig, build_model
from sensetwin.learning.trainer.train_task_args import MODEL_WIDTHS
from sensetwin.learning.trainer.train_task_data import groups_of


def build_config(args: argparse.Namespace, samples, *, model: str, file: ModelConfigFile | None = None) -> Any:
    """Returns the architecture to train, sized to the samples, from the flags or from a model file.

    Each model states its own shape and they share the three things the *data* decides: the observation width, the
    action width and the shaped rows. Everything else is the model's published configuration unless the run said
    otherwise, which is why ``--hidden-dim``'s default is read off :data:`MODEL_WIDTHS` and the flags of the other model
    were already refused.

    **A model file and the flags are two spellings of one statement, not two sources.** When ``--model-config`` names a
    file this function builds what the file describes and no architecture flag is read at all — the clash was refused in
    :func:`main` before anything was built — and the fields the file cannot state are the ones the dataset supplies. The
    flag path builds a model with **no sensed input**: the sensor side is the file's ``sensors:`` block and has no
    command-line spelling (:mod:`policy.config_file`), so a run that names no file reads state alone.

    Args:
        args: Parsed command line.
        samples: The training frames; its dimensions are the things the architecture cannot invent.
        model: Which model to build, one of :data:`policy.MODEL_BUILDERS`.
        file: The model file the run named, or ``None`` when the flags are the statement.

    Returns:
        The configuration, of the type the model's registry entry names.

    Raises:
        ValueError: If the run states a setting the model cannot hold - a chunk the network cannot halve, a width its
            normalisation cannot group.
        ConfigFileError: If a setting in the file is unknown, wrongly typed, or overwritten by the class it is set on.
    """
    if file is not None:
        return file.build(
            observation_dim=samples.observation_dim,
            action_dim=samples.action_dim,
            chunk_size=int(args.chunk or samples.chunk_size),
            seed=int(args.seed),
        )
    chunk_size = int(args.chunk or samples.chunk_size)
    width = int(args.hidden_dim if args.hidden_dim is not None else MODEL_WIDTHS[model])
    if model == "dp3":
        return DP3Config(
            observation_dim=samples.observation_dim,
            action_dim=samples.action_dim,
            chunk_size=chunk_size,
            denoiser=DenoiserCfg(name=str(args.denoiser), width=width, heads=int(args.nheads)),
            point_dim=width,
            diffusion_steps=int(args.diffusion_steps),
            inference_steps=min(int(args.diffusion_inference_steps), int(args.diffusion_steps)),
            beta_schedule=str(args.diffusion_schedule),
            sample_seed=int(args.seed),
        )
    if model == "ode":
        return ODEConfig(
            observation_dim=samples.observation_dim,
            action_dim=samples.action_dim,
            chunk_size=chunk_size,
            denoiser=DenoiserCfg(name=str(args.denoiser), width=width, heads=int(args.nheads)),
            sample_seed=int(args.seed),
        )
    if model == "vla_wam":
        return VLAWAMConfig(
            observation_dim=samples.observation_dim,
            action_dim=samples.action_dim,
            chunk_size=chunk_size,
            hidden_dim=width,
            nheads=int(args.nheads),
            dropout=float(args.dropout),
            sample_seed=int(args.seed),
        )
    if model == "dp":
        return DiffusionConfig(
            observation_dim=samples.observation_dim,
            action_dim=samples.action_dim,
            chunk_size=chunk_size,
            # The denoiser is chosen by name and its width is `--hidden-dim`: the U-Net's first level, whose deeper
            # levels are its doubles, or a transformer's token width. `--nheads` reaches only a block that attends, so
            # the tool refuses it for the U-Net before this point rather than handing it to a convolution.
            denoiser=DenoiserCfg(name=str(args.denoiser), width=width, heads=int(args.nheads)),
            diffusion_steps=int(args.diffusion_steps),
            inference_steps=int(args.diffusion_inference_steps),
            beta_schedule=str(args.diffusion_schedule),
            # The noise a call starts from is drawn from a generator seeded with the run's own seed, so the checkpoint
            # carries the seed its evaluations were taken at and repeating them needs no second flag.
            sample_seed=int(args.seed),
        )
    return ACTConfig(
        observation_dim=samples.observation_dim,
        action_dim=samples.action_dim,
        chunk_size=chunk_size,
        hidden_dim=width,
        dim_feedforward=int(args.dim_feedforward),
        encoder_layers=int(args.enc_layers),
        decoder_layers=int(args.dec_layers),
        nheads=int(args.nheads),
        latent_dim=int(args.latent_dim),
        dropout=float(args.dropout),
        kl_weight=float(args.kl_weight),
    )


def resolve_config(
    args: argparse.Namespace, samples: Samples, model: str, model_file: ModelConfigFile | None
) -> Any | int:
    try:
        config = build_config(args, samples, model=model, file=model_file)
    except ConfigFileError as exc:
        # A file's own refusals carry the path and the dotted setting already, so they are printed as they are rather
        # than behind a "--model-config" prefix that would say what the message's own first line says.
        print(f"{exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        # The architecture is checked here and not at parse time because two of its numbers are the dataset's: which
        # views carry frames, and how wide the observation and action rows are. A chunk the network cannot halve is the
        # model's own refusal and arrives here too.
        print(f"model: {exc}", file=sys.stderr)
        return 3
    return config


def build_policy(
    model: str,
    config: Any,
    train: Samples,
    keys: tuple[str, ...],
    samples: Samples,
    args: argparse.Namespace,
    dataset: Dataset,
) -> tuple[Any, dict, CheckpointIdentity] | int:
    try:
        policy = build_model(
            model,
            config=config,
            normalizer=Normalizer.from_arrays(train.observation.numpy(), train.action.numpy()),
            groups=groups_of(keys),
            observation_names=samples.observation_names,
            action_names=samples.action_names,
            metadata={
                "dataset": str(args.dataset),
                "observation_keys": list(keys),
                "cameras": list(samples.cameras),
                # Which views the dataset itself carries, which is not the same list: a model reads the cameras its
                # model file names, and the collection may have rendered more than one (`policy.config_file`).
                "cameras_held": list(dataset.videos),
                "encoders": list(config.sensors.encoder_summary()),
            },
            # The dataset's own space and representation, carried on the model as well as in the identity: the
            # environment's action channel is the action term's coding of a *target*, so whoever serves this model has
            # to know what its answers mean (`policy.actions`).
            space=samples.space,
            representation=samples.representation,
        )
    except ValueError as exc:
        # The blocks are built here, which is where a name that is registered nowhere, an import path that does not
        # import, and a model the catalogue does not have are found. A traceback for any of them is a usage error
        # reported as a crash, and the run directory does not exist yet either way.
        print(f"model: {exc}", file=sys.stderr)
        return 3
    source = dict(dataset.source)
    identity = CheckpointIdentity(
        spec_hash=str(source.get("spec_hash", "")),
        task_id=str(source.get("task_id", dataset.tasks[0] if dataset.tasks else "")),
        groups=policy.groups,
        observation_names=samples.observation_names,
        action_names=samples.action_names,
        space=samples.space,
        representation=samples.representation,
        chunk_size=config.chunk_size,
        fps=samples.fps,
        cameras=samples.cameras,
    )
    return policy, source, identity
