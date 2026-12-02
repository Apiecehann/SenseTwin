"""Train a policy on a dataset a collect run wrote.

This is the middle of the three stages, and it is the one that needs no simulator at all: it reads a dataset
(:func:`export.read_dataset`), selects the observation it was told to train on, fits a model (:func:`policy.fit`), and
writes one checkpoint. Everything it knows about the demonstrations comes out of the dataset's own manifest - the task
it was recorded from, the space, the representation, the control rate and the spec hash - so the checkpoint's identity
is a chain of custody rather than a claim::

    collect:  run.json -> dataset manifest `source` -> spec_hash, task_id, groups
    train:    -> checkpoint `identity`
    eval:     -> compared against the environment it is about to run on, and refused when they differ

**Which model is fitted is `--model`, and it is a word from the registry** (`policy.registry.MODEL_POLICIES`): ``act``
(the default, a transformer over the demonstrated chunk) or ``dp`` (Diffusion Policy, a denoiser over the horizon,
`docs/09-policy` §11). The two are built by the same stage, from the same dataset, by the same loop, and the checkpoint
says which one it holds - so the evaluation stage loads it without being told. Everything else the run is told is either
shared (the observation set, the budget, the optimiser) or belongs to one model, and **a flag of the other model is
refused rather than ignored**: `--diffusion-steps` is a denoiser's, `--nheads` is attention's — ACT's transformer reads
it and so does a transformer denoiser, but a convolutional one has no heads to configure — and a run that stated a
setting the model it is building cannot hold would be a setting that never landed.

::

    python tools/train_task.py --dataset runs/<task>/<run>/datasets/joint-absolute/hdf5 --epochs 200
    python tools/train_task.py --dataset <path> --observation policy --chunk 32 --device cpu --epochs 2
    python tools/train_task.py --dataset <path> --model dp --diffusion-steps 100 --steps 20000
    python tools/train_task.py --dataset <path> --model-config examples/train-act/model.yml --epochs 200

**A model is stated by flags or by a file, and never by both.** ``--model-config`` names a YAML file that says which
model it configures and what that model's shape is (:mod:`policy.config_file`); the file speaks the *configuration
class's* own field names, so it can state a setting no flag reaches (``pre_norm``, ``beta_end``, ``embed_dim``). A run
that named a file and then stated one of the model flags is refused, for the same reason a flag of the wrong model is: a
setting that would never land must not look like one that did.

**What the model reads is the file's own statement, and no flag states it.** The sensor side — which camera views the
model reads and what reads each one — is one ``sensors:`` block whichever model is being built, and it is stated *only*
there: a run with no ``--model-config`` trains a model with no sensed input at all. That is one rule rather than a
missing flag - the sheet a checkpoint was trained from is the sheet that says what it reads - and the run's log line
says when a dataset holds frames the model is not reading, so the omission is a statement rather than a silence.

The observation keys are **prefixes**: ``policy`` takes the whole group, ``privileged.cup_pos_in_base`` takes that term's
four columns. A term-selected model is trainable and is not runnable through the runtime as it stands, because a run
declares groups and not terms - it will be refused by its own width check rather than silently fed the wrong columns,
which is what the refusal is for. See ``docs/09-policy``.

A diffusion policy's **denoiser** is chosen by name too (`policy.denoisers`, `docs/09-policy` §11c): ``--denoiser unet``
is the published one-dimensional convolutional U-Net and is the default, ``--denoiser vit`` is a transformer over the
action horizon. The two are built at the same width and depth and are handed the same condition - the step, the
observation, and one vector per sensed input, each through the encoder that camera or sensor names - so a run that swaps
one for the other varies how the horizon is mixed and nothing else. What the run trained is recorded under ``denoiser`` in
its ``model.json``, and ``--nheads`` is read by the transformer denoiser (and by ACT's) and refused by the U-Net, which
has no heads to configure.

**A model's cameras are pictures the model reads**, one encoder per camera, and the frames come from the dataset's
**videos** — which only the LeRobot copy of a collection carries (`docs/10-export` §5), so a dataset that holds none of
the views the model names is refused by name rather than trained on. The frames are read per batch and never
materialised for the whole dataset (`policy.data.Frames`), which is what keeps a collection of a few dozen episodes
inside a machine's memory.

**A dataset may hold more views than the model reads.** A collection keeps every view its task observed, and a model is
trained on the views its ``sensors.cameras`` *names* — ``[wrist]`` on a two-camera collection reads the wrist and never
opens the scene's frames. The two lists are recorded separately for that reason: the checkpoint's identity carries the
model's own axis, ``cameras_held`` carries the dataset's own, and the run that evaluates such a checkpoint observes the
collection's views while the model reads a selection of them (`policy.adapter.ModelController.images`, `docs/09-policy`
§7a).

**What reads a camera is chosen per camera, in the same block** (`policy.encoders`, `docs/09-policy` §7b).
``backbone``/``pretrained`` are the default — the torchvision ResNet every existing checkpoint was trained through —
and ``encoders`` is one entry per view that differs from it::

    sensors:
      cameras: [wrist, scene]
      backbone: resnet34                     # behind every view that names no encoder of its own
      encoders:
        - {source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true}
        - {source: scene, name: my_encoders.blocks:DepthEncoder}

``name`` is a block: ``resnet``, ``timm`` (any model in timm's catalogue, pretrained or random), or
``module.path:Attribute`` for a user's own. An entry whose block is not ``resnet`` states its own ``model``, because
``backbone: resnet18`` would otherwise quietly mean a *different* resnet18; a view with no entry of its own is read
through the default.

::

    python tools/train_task.py --dataset runs/<task>/<run>/datasets/joint-absolute/lerobot \
        --model-config examples/train-dp/model.yml --epochs 200

**The budget is stated in steps or in epochs, and they are one statement in two units.** ``--epochs`` is passes over the
training frames, which is what a run does; ``--steps`` is optimiser steps, which is what two runs are comparable at: the
same 20,000 steps is the same amount of fitting whether the dataset holds fifty episodes or sixty-four, while the same
number of epochs is less fitting for the larger one. The two are mutually exclusive; a step budget is converted against
the training half's own frame count and the run prints the epochs and the steps it landed on.

**Two checkpoints are written, and the best epoch is what ``policy.pt`` holds.** The loop restores the best validation
epoch into the policy (:func:`policy.train.fit`), so ``policy.pt`` is the best epoch it measured; ``policy_last.pt`` is
where the run stopped, written when that is a different epoch. Each is self-contained - weights, architecture,
normalisation statistics and identity - so either is evaluated by naming it.

The exit code is ``0`` when a checkpoint was written and ``3`` on a usage error - a dataset that cannot be read, an
observation key that selects nothing, a camera the dataset holds no frames of, a sensor block that names no camera or no
model, or a device this machine does not have.

**What lives where.** This file is the tool's face: the docstring above is the tool's contract and ``main`` below
keeps the stages of a run in their order, with the parser in it, because ``--help`` is built from this file's first
docstring line. The siblings beside it hold the stages by subject - ``tools/train_task_args`` the flag vocabulary and
the refusals, ``tools/train_task_data`` the samples, the split and the budget, ``tools/train_task_model`` the
configuration, the model and the identity, ``tools/train_task_report`` the run's lines and its run directory, and
``tools/train_task_run`` the fit, the checkpoints and the summary. Every name that was importable from here before
the split still is: it is re-exported below.
"""

from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
from scripts._cuda_env import ensure_venv_cuda_ld_path as _ensure_cuda; _ensure_cuda()

import argparse
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sensetwin.config.settings import ConfigFileError
from sensetwin.learning.export import Dataset, ExportError, READERS, read_dataset
from sensetwin.runtime.runlog import RunDir, RunInfo
from sensetwin.learning.policies import ACTConfig, CAMERA_GROUP, CheckpointIdentity, DenoiserCfg, DiffusionConfig, DIFFUSION_SCHEDULES, EpochReport, MODEL_BUILDERS, MODEL_CONFIGS, ModelConfigFile, Normalizer, Samples, build_model, denoiser_names, evaluate, fit, read_model_config, samples_from, save_checkpoint

from sensetwin.learning.trainer.train_task_args import ACT_FLAGS, ATTENTION_FLAGS, DEFAULT_CHUNK, DEFAULT_EPOCHS, DP_FLAGS, MODEL_FLAGS, MODEL_WIDTHS, _flags_given, refuse_budget, resolve_model
from sensetwin.learning.trainer.train_task_data import budget_epochs, groups_of, read_samples, split_and_budget, steps_per_epoch
from sensetwin.learning.trainer.train_task_model import build_config, build_policy, resolve_config
from sensetwin.learning.trainer.train_task_report import camera_line, epoch_printer, format_epoch, model_line, open_run
from sensetwin.learning.trainer.train_task_run import fit_and_write, weight_snapshots


def seed_everything(seed: int) -> None:
    """Seeds every global generator this run draws from, before anything is built.

    Four draws decide a run and they are not one draw: the weights' initialisation and the dropout mask come from
    torch's global generators, while the split and the shuffling take a ``torch.Generator`` seeded from the same value
    (:mod:`policy.data`, :mod:`policy.train`). ``torch.manual_seed`` seeds the CPU generator **and every device's** —
    ``torch.cuda.manual_seed_all`` is what it calls — so the default ``--device cuda:0``, where a dropout mask is drawn,
    is covered by the same call and needs no second one. This is one named place because a run that is not reproducible
    in all four draws is not reproducible, and the tests measure that rather than assuming it.

    Args:
        seed: The run's seed, from ``--seed``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv: list[str] | None = None) -> int:
    """Runs the training stage.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python tools/train_task.py", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default="act",
        choices=sorted(MODEL_BUILDERS),
        help="which model to train: 'act' (a transformer over the demonstrated chunk) or 'dp' (Diffusion Policy, a "
        "denoiser over the action horizon - the published convolutional U-Net by default, a transformer with "
        "--denoiser vit). The checkpoint records the word, so the evaluation stage is not told it. A flag of the other "
        "model is refused rather than ignored",
    )
    parser.add_argument(
        "--model-config",
        default=None,
        metavar="FILE",
        help="YAML file naming the model it configures ('act' or 'dp') and the settings to change, e.g. "
        "examples/train-act/model.yml (see policy.config_file). The file states the model, so the flags that state it "
        "too are refused rather than ignored: one statement of one thing. It is also the only place the model's sensor "
        "side is stated — which cameras it reads, and what reads each one, as one 'sensors:' block — so a run with no "
        "file trains a model with no sensed input. Everything the file does not name keeps the value the config class "
        "declares",
    )
    parser.add_argument("--dataset", required=True, help="a dataset a collect run wrote: a directory, or an .h5 file")
    parser.add_argument(
        "--format",
        default=None,
        choices=sorted(READERS),
        help="file format of --dataset; recognized from the path when omitted",
    )
    parser.add_argument(
        "--observation",
        action="append",
        default=None,
        metavar="KEY",
        help="observation group or term the model reads; repeat for more than one, in column order (default: policy)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=DEFAULT_CHUNK,
        help="actions per prediction [control steps]; the dataset's own coding chunk when not given, which is what a "
        "relative dataset was coded against",
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"passes over the training frames (default: {DEFAULT_EPOCHS} when --steps is not given). An epoch is one "
        f"pass, so the steps it costs depend on how many frames the dataset holds",
    )
    budget.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="N",
        help="optimiser steps instead of epochs, converted against the training half's own frame count: "
        "ceil(N / ceil(train_frames / batch_size)) epochs, printed with the steps it lands on. This is the budget two "
        "datasets are comparable at, because it is the same amount of fitting whatever the dataset's size",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="samples per batch")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="fraction of the episodes held out for the validation loss, split by episode rather than by frame",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help=f"the model's own width: ACT's transformer width (default: {MODEL_WIDTHS['act']}) or Diffusion Policy's "
        f"denoiser width - the U-Net's first level, whose deeper levels are its doubles, or a transformer denoiser's "
        f"token width (default: {MODEL_WIDTHS['dp']})",
    )
    parser.add_argument("--dim-feedforward", type=int, default=3200, help="ACT: transformer feed-forward width")
    parser.add_argument("--enc-layers", type=int, default=4, help="ACT: layers in each encoder")
    parser.add_argument("--dec-layers", type=int, default=7, help="ACT: layers in the decoder; every one predicts the chunk")
    parser.add_argument(
        "--nheads",
        type=int,
        default=8,
        help="attention heads: ACT's transformer, or a transformer denoiser (--model dp --denoiser vit), which is refused "
        "by name for a convolutional denoiser that has no heads to configure",
    )
    parser.add_argument("--latent-dim", type=int, default=32, help="ACT: width of the CVAE's latent")
    parser.add_argument("--dropout", type=float, default=0.1, help="ACT: dropout probability")
    parser.add_argument("--kl-weight", type=float, default=10.0, help="ACT: weight of the KL term")
    parser.add_argument(
        "--denoiser",
        default="unet",
        choices=list(denoiser_names()),
        help="Diffusion Policy: which network predicts the noise. 'unet' is the published one-dimensional "
        "convolutional U-Net over the action horizon (the default, whose chunk has to halve into whole steps at its "
        "depth), 'vit' is a transformer over the horizon: one token per step, attention over all of them, and no "
        "halving. The two are built at the same width and depth and are handed the same condition, so the choice is "
        "how the horizon is mixed and not how the observation arrives (policy.denoisers, docs/09-policy §11c)",
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=100,
        help="Diffusion Policy: training timesteps of the noise schedule (the published 100). A sample is corrupted at "
        "one of them, drawn uniformly, and the model is asked for the noise back",
    )
    parser.add_argument(
        "--diffusion-inference-steps",
        type=int,
        default=100,
        help="Diffusion Policy: steps one answered chunk denoises, at most --diffusion-steps (the published 100). This "
        "is the number of network passes a chunk costs, and a shorter ladder is a coarser walk over the same schedule",
    )
    parser.add_argument(
        "--diffusion-schedule",
        default="squaredcos",
        choices=list(DIFFUSION_SCHEDULES),
        help="Diffusion Policy: the noise schedule, 'squaredcos' (the published one, which reaches pure noise at its "
        "last step) or 'linear' (which over 100 steps does not)",
    )
    parser.add_argument("--device", default="cuda:0", help="device to train on")
    parser.add_argument("--seed", type=int, default=0, help="seed of the split, the shuffling and the initialisation")
    parser.add_argument("--run-root", default="runs", help="parent directory for run directories")
    parser.add_argument("--tag", default="", help="label appended to the run directory name")
    parser.add_argument("--print-every", type=int, default=1, help="print every N epochs")
    args = parser.parse_args(argv)

    refusal = refuse_budget(args)
    if refusal is not None:
        return refusal
    resolved = resolve_model(argv, args)
    if isinstance(resolved, int):
        return resolved
    model, model_file = resolved

    # Seeded before anything is built: the initialisation, the dropout mask, the split and the shuffling are four
    # different draws, and a run that is not reproducible in all four is not reproducible.
    seed_everything(args.seed)

    resolved = read_samples(args, model_file)
    if isinstance(resolved, int):
        return resolved
    keys, dataset, samples = resolved

    resolved = split_and_budget(samples, args)
    if isinstance(resolved, int):
        return resolved
    train, validation, epochs = resolved

    resolved = resolve_config(args, samples, model, model_file)
    if isinstance(resolved, int):
        return resolved
    config = resolved

    resolved = build_policy(model, config, train, keys, samples, args, dataset)
    if isinstance(resolved, int):
        return resolved
    policy, source, identity = resolved

    run, parameters = open_run(
        identity, args, keys, samples, dataset, config, epochs, model, model_file, policy, train, validation
    )

    return fit_and_write(
        policy, train, validation, epochs, args, config, run, dataset, source, identity, model, parameters
    )


if __name__ == "__main__":
    raise SystemExit(main())
