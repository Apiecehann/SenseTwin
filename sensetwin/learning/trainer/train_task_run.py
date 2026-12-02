"""The fit ``tools/train_task.py`` runs, the checkpoints it writes and the summary it closes with.

The artefact is written before the offline measurement on purpose: the checkpoint is what the run produced and the
error on the held-out episodes is a *check* on it, so a check that fails must not lose the fitting that made it worth
checking. The second checkpoint is written only when the run stopped off its best epoch, and it holds that epoch's own
weights.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from sensetwin.learning.export import Dataset
from sensetwin.runtime.runlog import RunDir
from sensetwin.learning.policies import CheckpointIdentity, Samples, evaluate, fit, save_checkpoint
from sensetwin.learning.trainer.train_task_data import steps_per_epoch
from sensetwin.learning.trainer.train_task_report import epoch_printer


def weight_snapshots(store: dict):
    """Returns a callback that keeps the weight sets :func:`policy.fit` hands back.

    Args:
        store: Dictionary the callback writes into, under the kind it was given (``"best"``, ``"last"``).

    Returns:
        The callback.
    """
    def take(kind: str, weights: dict) -> None:
        """Records one of the loop's weight sets."""
        store[kind] = weights

    return take


def fit_and_write(
    policy: Any,
    train: Samples,
    validation: Samples,
    epochs: int,
    args: argparse.Namespace,
    config: Any,
    run: RunDir,
    dataset: Dataset,
    source: dict,
    identity: CheckpointIdentity,
    model: str,
    parameters: int,
) -> int:
    try:
        kept: dict[str, dict] = {}
        report = fit(
            policy,
            train,
            validation,
            epochs=epochs,
            batch_size=int(args.batch_size),
            chunk_size=config.chunk_size,
            learning_rate=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
            device=args.device,
            seed=int(args.seed),
            log=epoch_printer(int(args.print_every)),
            # Both epochs' weights are kept, not just the one the loop leaves in the policy: the best checkpoint is the
            # one an evaluation should run, and the last is where the run stopped and what a `--steps` budget's tail
            # looks like - and after the loop restores the best, the last exists nowhere else.
            snapshot=weight_snapshots(kept),
        )
    except ValueError as exc:
        run.close({"error": str(exc)})
        print(f"{exc}", file=sys.stderr)
        return 3
    except BaseException as exc:  # noqa: BLE001 - a failed run must still leave a readable directory
        run.close({"error": f"{type(exc).__name__}: {exc}"})
        raise

    run.write_json("history.json", report.to_dict())
    # The artefact is written before the measurement, deliberately: the checkpoint is what the run produced and the
    # offline error is a *check* on it, so a failure in the check must not lose the training. A measurement that can
    # only be taken after twenty minutes of fitting is not a reason to hold the twenty minutes hostage.
    provenance = {
        "path": str(args.dataset),
        "episodes": dataset.num_episodes,
        "frames": dataset.num_frames,
        "tasks": list(dataset.tasks),
        "source": source,
        "reconstruction": {key: float(value) for key, value in dataset.reconstruction.items()},
    }
    training = report.to_dict()
    checkpoint = save_checkpoint(
        run.path / "policy.pt", policy, identity=identity, dataset=provenance, training=training
    )
    print(f"[train] checkpoint {checkpoint} ({checkpoint.stat().st_size / 1e6:.2f} MB)")
    # The second file is written when the run stopped somewhere other than its best epoch, and then it holds that
    # epoch's own weights: after a long budget the two are different models, and a later experiment that wants "where
    # the run ended" rather than "the best it measured" cannot recover them from the first file. When the last epoch
    # *is* the best - which is every run with no validation half - the two are the same weights and `policy.pt` is the
    # final checkpoint; a second 130 MB copy of them would say nothing. Both files are self-contained checkpoints.
    final = None
    if kept.get("last") is not None and report.best_epoch != len(report.epochs):
        final = save_checkpoint(
            run.path / "policy_last.pt",
            policy,
            identity=identity,
            dataset=provenance,
            training=training,
            weights=kept["last"],
        )
        print(
            f"[train] final checkpoint {final} ({final.stat().st_size / 1e6:.2f} MB, epoch {len(report.epochs)}; "
            f"the best was epoch {report.best_epoch})"
        )
    # The offline check: the training loss is in normalised space and means nothing until it is multiplied back. This
    # is the same quantity in the environment's own units, on the held-out episodes, and it needs no simulator - so a
    # policy can be shown to be unable to do the task before twenty minutes of roll-outs are spent finding out.
    offline = evaluate(
        policy, validation, chunk_size=config.chunk_size, batch_size=int(args.batch_size), device=args.device
    )
    run.write_json("offline.json", offline)
    losses = [epoch for epoch in report.epochs if epoch.validation_loss is not None]
    best = "n/a" if report.best_validation_loss is None else f"{report.best_validation_loss:.6f}"
    total_steps = int(sum(epoch.steps for epoch in report.epochs))
    payload = {
        "checkpoint": str(checkpoint),
        "checkpoint_last": None if final is None else str(final),
        "model": model,
        "epochs": len(report.epochs),
        "steps": total_steps,
        "steps_per_epoch": int(steps_per_epoch(train.num_frames, args.batch_size)),
        "steps_requested": None if args.steps is None else int(args.steps),
        "best_epoch": report.best_epoch,
        "best_validation_loss": report.best_validation_loss,
        "final_train_loss": report.last.train_loss,
        "final_train_terms": {name: float(value) for name, value in report.last.train_terms.items()},
        "parameters": int(parameters),
        "train_frames": train.num_frames,
        "validation_frames": validation.num_frames,
        "wall_s": report.wall_s,
        "validation_measured": bool(losses),
        "offline": offline,
    }
    run.close(payload)
    print(
        f"[train] {len(report.epochs)} epochs, {total_steps} optimiser steps in {report.wall_s:.1f}s; best "
        f"{'validation' if losses else 'train'} loss {best} at epoch {report.best_epoch}"
    )
    print(
        f"[train] offline on {offline['frames']} held-out frames: mean |error| {offline['overall']:.5f}, "
        f"worst channel {offline['worst'][0]} at {offline['worst'][1]:.5f} (the actions' own units)"
    )
    return 0
