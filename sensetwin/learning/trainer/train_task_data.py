"""The dataset half of ``tools/train_task.py``: the samples it selects, the split it makes and the budget it buys.

Three statements about the same rows, kept in one file for that reason: the observation keys and the columns they
select, the episode-wise split into a training and a validation half, and the epoch count a step budget converts to
against the training half's own frame count. The width the model is built to and the schedule it is fitted on are
both measured on these frames, so a reader of either wants the other beside it.
"""

from __future__ import annotations

import argparse
import sys

from sensetwin.sim.deps.settings import ConfigFileError
from sensetwin.learning.export import Dataset, ExportError, read_dataset
from sensetwin.learning.policies import ModelConfigFile, Samples, samples_from
from sensetwin.learning.trainer.train_task_args import DEFAULT_EPOCHS


def steps_per_epoch(frames: int, batch_size: int) -> int:
    """Returns the optimiser steps one pass over ``frames`` frames takes.

    One pass is ``ceil(frames / batch_size)`` steps and not the floor: :meth:`policy.data.Samples.chunks` yields a short
    last batch rather than dropping it, so the frames at the end of the shuffled order are fitted on like any other.

    Args:
        frames: Training frames [-].
        batch_size: Samples per batch [-].

    Returns:
        Steps per epoch [-].

    Raises:
        ValueError: If the batch size is not positive.
    """
    if int(batch_size) < 1:
        raise ValueError(f"--batch-size is positive; got {batch_size}")
    return (int(frames) + int(batch_size) - 1) // int(batch_size)


def budget_epochs(steps: int, frames: int, batch_size: int) -> int:
    """Returns the epochs a step budget is worth against the training half's own size.

    **A step budget is the budget two training runs are comparable at.** The same 20,000 optimiser steps is the same
    amount of fitting whether the dataset holds fifty episodes or sixty-four, while the same number of *epochs* is less
    fitting for the larger one - so a study that varies the dataset states its budget in steps and this converts it.
    An epoch is one pass over the training frames, so the conversion is ``ceil(steps / steps_per_epoch)``, and the run
    prints the epoch count and the step count it actually landed on.

    Args:
        steps: Optimiser steps asked for [-].
        frames: Training frames [-].
        batch_size: Samples per batch [-].

    Returns:
        Epochs to run [-].

    Raises:
        ValueError: If the step budget is not positive, or the training half holds no frames to spend it on.
    """
    if int(steps) < 1:
        raise ValueError(f"--steps is positive; got {steps}")
    per_epoch = steps_per_epoch(frames, batch_size)
    if per_epoch < 1:
        raise ValueError("--steps needs a training half with frames in it, and this one holds none")
    return (int(steps) + per_epoch - 1) // per_epoch


def groups_of(keys: tuple[str, ...]) -> tuple[str, ...]:
    """Returns the observation **groups** a list of keys reads, in first-seen order.

    A key names a group (``"policy"``) or one of its terms (``"policy.joint_pos_rel"``), and a model's input is one row
    per *group*: which terms of it the model reads is the dataset's selection and travels as the model's channel names
    (`policy.adapter.ModelController`). So several keys of one group are **one** group rather than one entry each, and
    the first-seen order is the order the model's rows are concatenated in.

    This is not tidiness. One entry per key made the group list ``("policy", "policy", "policy", "policy")`` for four
    term keys of one group, and ``policy.act.ACTPolicy.observation_tensor`` then concatenated the row four times: a
    model built for seventeen channels was handed sixty-eight, and the training stage refused itself with a message
    about a width no dataset ever had.

    Args:
        keys: Observation group or term names, in the order the model's columns are in.

    Returns:
        The distinct group names, in the order they first appear.
    """
    return tuple(dict.fromkeys(key.split(".")[0] for key in keys))


def read_samples(
    args: argparse.Namespace, model_file: ModelConfigFile | None
) -> tuple[tuple[str, ...], Dataset, Samples] | int:
    keys = tuple(args.observation) if args.observation else ("policy",)
    # Which views the model reads is the model file's `sensors.cameras`, and nothing else states it: a run with no file
    # reads no camera at all. Resolved here because the frame selection below is what reads the dataset's videos, so the
    # list has to exist before the dataset is cut - and building the block is where a sheet whose sensor side cannot be
    # built (an encoder naming a view its own cameras do not hold, a backbone this tier does not carry) is found, which
    # is a message about the file and not a traceback out of a constructor.
    try:
        cameras = () if model_file is None else model_file.cameras()
    except ConfigFileError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    try:
        dataset = read_dataset(args.dataset, args.format)
    except (ExportError, OSError) as exc:
        print(f"dataset: {exc}", file=sys.stderr)
        return 3
    try:
        samples = samples_from(dataset, observation_keys=keys, cameras=cameras,
                               sensors=None if model_file is None else model_file.sensors_cfg(),
                               chunk_size=args.chunk or None)
    except ValueError as exc:
        print(f"observation: {exc}", file=sys.stderr)
        return 3
    if samples.representation != "absolute":
        # A run steps an environment with *absolute* joint targets, and a coded row is an offset: a `relative` row is
        # measured from the state at its chunk's start and a `delta` row from the previous action. Training on them and
        # then feeding the model's answer to `env.step` sends offsets where targets belong, and nothing downstream can
        # see it. Decoding is `export.decode`'s job - it is implemented and measured (docs/10-export §4) - and
        # it is not wired into this path, so the dataset is refused rather than half-trained on.
        print(
            f"dataset: this one is coded in the '{samples.representation}' representation, whose rows are offsets from a "
            f"reference rather than absolute actions; the runtime steps absolute targets, and decoding a coded row with "
            f"export.decode is not wired into the training path. Export with --export-representation absolute",
            file=sys.stderr,
        )
        return 3
    return keys, dataset, samples


def split_and_budget(samples: Samples, args: argparse.Namespace) -> tuple[Samples, Samples, int] | int:
    try:
        train, validation = samples.split(validation_fraction=args.validation_fraction, seed=args.seed)
    except ValueError as exc:
        print(f"split: {exc}", file=sys.stderr)
        return 3

    try:
        # The step budget is converted here and not at parse time: it is measured against the *training half*, whose
        # frame count is not knowable from the command line.
        epochs = (
            budget_epochs(args.steps, train.num_frames, args.batch_size)
            if args.steps is not None
            else int(DEFAULT_EPOCHS if args.epochs is None else args.epochs)
        )
    except ValueError as exc:
        print(f"budget: {exc}", file=sys.stderr)
        return 3
    return train, validation, epochs
