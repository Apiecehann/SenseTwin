"""What ``tools/train_task.py`` prints, and the run directory it opens around those lines.

The lines are the model's own - a transformer's width and layers are not a denoiser's schedule and ladder - and the
epoch callback is the same line the loop prints and a reader greps. ``open_run`` is the stage that turns the resolved
run into a directory: its identity record, its three JSON files, the parameter counts a later stage reports and the
split line the budget was measured against.
"""

from __future__ import annotations

import argparse
from typing import Any

from sensetwin.learning.export import Dataset
from sensetwin.runtime.runlog import RunDir, RunInfo
from sensetwin.learning.policies import CAMERA_GROUP, CheckpointIdentity, EpochReport, ModelConfigFile, Samples
from sensetwin.learning.trainer.train_task_data import steps_per_epoch


def model_line(config: Any, model: str, parameters: int, trainable: int) -> str:
    """Returns the run's one-line description of what it is training.

    The fields are the model's own: a transformer has a width, four encoder and seven decoder layers and a KL weight, a
    diffusion policy has a denoiser, a noise schedule and two step counts. Printing one model's fields for the other
    would be a log line a reader cannot trust, so the two are written out separately and the shared part - the
    parameters, the trainable count when a body is frozen, and the encoders - is appended either way.

    Args:
        config: The configuration that was built.
        model: Which model it is.
        parameters: Total parameter count [-].
        trainable: Parameter count that receives a gradient [-].

    Returns:
        The line, without its leading ``[train]`` tag.
    """
    if model == "dp":
        head = (
            f"dp: denoiser={config.denoiser.describe()} chunk={config.chunk_size} steps={config.diffusion_steps} "
            f"inference={config.inference_steps} schedule={config.beta_schedule} embed={config.embed_dim}"
        )
    elif model == "dp3":
        head = (
            f"dp3: denoiser={config.denoiser.describe()} point_dim={config.point_dim} chunk={config.chunk_size} "
            f"steps={config.diffusion_steps} inference={config.inference_steps} schedule={config.beta_schedule}"
        )
    elif model == "ode":
        head = (
            f"ode: denoiser={config.denoiser.describe()} chunk={config.chunk_size} "
            f"ode_steps={config.ode_steps} solver={config.solver} embed={config.embed_dim}"
        )
    elif model == "vla_wam":
        head = (
            f"vla_wam: hidden={config.hidden_dim} heads={config.nheads} fast_layers={config.fast_layers} "
            f"slow_stride={config.slow_stride} ode_steps={config.ode_steps} chunk={config.chunk_size}"
        )
    else:
        head = (
            f"act: hidden={config.hidden_dim} layers={config.encoder_layers}+{config.decoder_layers} "
            f"chunk={config.chunk_size} kl_weight={config.kl_weight}"
        )
    return (
        f"{head} -> {parameters / 1e6:.2f}M parameters"
        # The trainable count is only interesting when it is not the whole model, which is exactly when an encoder was
        # frozen: a frozen body is parameters the run carries and never fits.
        + (f" ({trainable / 1e6:.2f}M trainable)" if trainable != parameters else "")
        + (
            f" ({', '.join(config.sensors.encoder_summary())} at "
            f"{config.sensors.channels(CAMERA_GROUP)}ch)"
            if config.sensors.has_sensors
            else ""
        )
    )


def camera_line(samples: Samples, dataset: Dataset) -> str:
    """Returns what a run reads as pictures, and which of the dataset's own views that leaves unread.

    A collection keeps every view its task observed, so a dataset that carries two cameras and a model that reads one is
    the ordinary case rather than a mistake (`policy.data.frames_from` selects by name) - and the fact worth printing is
    *which* views the model does not read: a reader who saw the model's list alone would have to open the dataset's own
    manifest to find out that the collection was a two-camera one.

    Args:
        samples: The training frames, whose ``cameras`` are the model's own image axis.
        dataset: The dataset they were read from.

    Returns:
        A clause for the run's log line; empty for a dataset that holds no frames at all.
    """
    held = [str(view) for view in dataset.videos]
    if samples.frames is None:
        # A dataset that carries pictures a model never reads is the one case this line exists for: without it, a run
        # that trained on state alone would say nothing about the frames it left on disk.
        return (
            f"; no camera read (the dataset holds {held}; a model that reads them names them in its model file's "
            f"'sensors.cameras')"
            if held
            else ""
        )
    height, width = samples.frames.shape
    unread = [view for view in held if view not in samples.cameras]
    return f"; cameras {list(samples.cameras)} at {width}x{height}" + (
        f" of {held} held (not read: {unread})" if unread else ""
    )


def format_epoch(report: EpochReport) -> str:
    """Returns one epoch as a single line.

    Args:
        report: The epoch's report.

    Returns:
        A line naming the epoch, its loss, the terms the model's objective is made of, its validation loss when there is
        one, and its largest gradient norm. The terms are the model's own, so ACT prints an ``l1`` and a ``kl`` here and
        a diffusion policy the ``mse`` of its noise, without this function knowing which model it was handed.
    """
    validation = "" if report.validation_loss is None else f" val={report.validation_loss:8.5f}"
    terms = "".join(f" {name}={value:8.5f}" for name, value in report.train_terms.items())
    return (
        f"[train] epoch {report.epoch:4d} ({report.steps:4d} steps, {report.wall_s:6.1f}s) "
        f"loss={report.train_loss:8.5f}{terms}{validation} "
        f"grad={report.gradient_norm:8.4f}"
    )


def epoch_printer(every: int):
    """Returns a callback that prints every ``every``-th epoch.

    Args:
        every: Print one epoch in this many.

    Returns:
        The callback :func:`policy.fit` takes.
    """
    def report(epoch: EpochReport) -> None:
        """Prints the epoch when it is one of the ones asked for."""
        if every <= 1 or epoch.epoch % every == 0:
            print(format_epoch(epoch))

    return report


def open_run(
    identity: CheckpointIdentity,
    args: argparse.Namespace,
    keys: tuple[str, ...],
    samples: Samples,
    dataset: Dataset,
    config: Any,
    epochs: int,
    model: str,
    model_file: ModelConfigFile | None,
    policy: Any,
    train: Samples,
    validation: Samples,
) -> tuple[RunDir, int]:
    info = RunInfo(
        task_id=identity.task_id or "OSL-Policy",
        mode="train",
        seed=args.seed,
        num_envs=0,
        tag=args.tag,
        extra={
            "dataset": str(args.dataset),
            "observation_keys": list(keys),
            "cameras": list(samples.cameras),
            "cameras_held": list(dataset.videos),
            "encoders": list(config.sensors.encoder_summary()),
            "epochs": int(epochs),
            "steps": None if args.steps is None else int(args.steps),
            "batch_size": int(args.batch_size),
            "device": str(args.device),
            "model": model,
            # The file the architecture came from, when it came from one: the run's own record then says which sheet
            # the numbers in `model.json` were read off, which is the thing a reader of a sweep cannot reconstruct.
            "model_config": None if model_file is None else str(model_file.path),
        },
    )
    run = RunDir(args.run_root, info)
    parameters = sum(parameter.numel() for parameter in policy.parameters())
    trainable = sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
    print(f"[train] {run.path}")
    print(
        f"[train] dataset {args.dataset}: {dataset.num_episodes} episodes, {dataset.num_frames} frames, "
        f"{samples.space}/{samples.representation}, action_dim={samples.action_dim}"
    )
    print(
        f"[train] reading {list(keys)} -> {samples.observation_dim} channels "
        f"({len(samples.observation_names)} columns, e.g. {list(samples.observation_names[:3])})"
        + camera_line(samples, dataset)
    )
    print(
        f"[train] split: {train.num_episodes} train episodes ({train.num_frames} frames), "
        f"{validation.num_episodes} validation ({validation.num_frames})"
    )
    if args.steps is not None:
        per_epoch = steps_per_epoch(train.num_frames, args.batch_size)
        print(
            f"[train] budget: {args.steps} optimiser step(s) over {train.num_frames} training frame(s) at batch "
            f"{args.batch_size} = {per_epoch} step(s)/epoch -> {epochs} epoch(s) ({epochs * per_epoch} steps)"
        )
    print(f"[train] {model_line(config, model, parameters, trainable)}")
    run.write_json(
        "dataset.json",
        {
            "path": str(args.dataset),
            "manifest": dataset.to_dict(),
            "observation_keys": list(keys),
            "samples": samples.summary(),
            "train": {"episodes": train.num_episodes, "frames": train.num_frames},
            "validation": {"episodes": validation.num_episodes, "frames": validation.num_frames},
        },
    )
    run.write_json(
        "model.json",
        {
            **config.to_dict(),
            "parameters": int(parameters),
            "trainable_parameters": int(trainable),
            "model": model,
            "model_config": None if model_file is None else str(model_file.path),
        },
    )
    run.write_json("identity.json", identity.to_dict())
    return run, parameters
