"""The best epoch: the loss the report's minimum names, and the weights the loop leaves in the policy.

``restore_best`` is the flag both sides of this file sit on: what is measured here is which epoch's tensors the
returned policy holds, and that both sets were handed over before the restore overwrote one of them, which a
report alone cannot show.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from policy.data import Samples
from policy.train import EpochReport, fit

from _train_scene import _BATCH, _LEARNING_RATE, _policy, _RESTORE_EPOCHS, _samples, _TRAP


def _restore_fixture() -> tuple[Samples, Samples]:
    """Returns a training half and a validation half whose actions are a different function of the observation.

    The trap is what makes ``restore_best`` observable: the model keeps fitting the training mapping, so its validation
    loss rises and the best epoch is an early one rather than the last.
    """
    samples = _samples()
    train, validation = samples.split(validation_fraction=0.5, seed=2)
    return train, replace(validation, action=_TRAP * validation.action)


# ---------------------------------------------------------------------------- the best epoch


def test_fit_reports_the_lowest_validation_loss_and_the_epoch_it_came_from() -> None:
    """Reports the best epoch as the minimum over the history, which is what the loop claims to hand back."""
    samples = _samples()
    train, validation = samples.split(validation_fraction=0.5, seed=2)
    report = fit(_policy(train), train, validation, epochs=6, batch_size=_BATCH, device="cpu", seed=1)
    losses = [epoch.validation_loss for epoch in report.epochs]
    assert all(loss is not None for loss in losses)
    assert report.best_validation_loss == min(losses)
    assert report.epochs[report.best_epoch - 1].validation_loss == report.best_validation_loss
    assert report.validation_episodes == validation.num_episodes
    assert report.validation_frames == validation.num_frames
    assert report.train_frames == train.num_frames


def test_restore_best_leaves_the_best_epochs_weights_in_the_policy() -> None:
    """Restores the best epoch's weights, and shows the returned policy is not holding the last epoch's.

    The weights each epoch ends with are captured through the ``log`` callback, which runs before the restore, so the
    returned policy is compared with the exact tensors the best epoch produced - and shown not to be the last epoch's.
    Measured on this fixture at twenty epochs: the best epoch is the second, and its validation loss is 7.476 against
    7.975 at the last epoch, because the trap makes learning the training task a loss on the validation half.
    """
    train, validation = _restore_fixture()
    policy = _policy(train)
    snapshots: dict[int, dict[str, torch.Tensor]] = {}

    def snapshot(epoch: EpochReport) -> None:
        """Records the weights the policy ends the epoch with."""
        snapshots[epoch.epoch] = {name: value.detach().clone() for name, value in policy.state_dict().items()}

    report = fit(
        policy,
        train,
        validation,
        epochs=_RESTORE_EPOCHS,
        batch_size=_BATCH,
        device="cpu",
        seed=5,
        learning_rate=_LEARNING_RATE,
        restore_best=True,
        log=snapshot,
    )
    last = report.epochs[-1].epoch
    assert report.best_epoch <= 5, "the fixture has to make the best epoch an early one"
    assert report.best_epoch != last
    for name, value in policy.state_dict().items():
        assert torch.equal(value, snapshots[report.best_epoch][name]), name
    assert any(
        not torch.equal(value, snapshots[last][name]) for name, value in policy.state_dict().items()
    ), "the returned weights are the last epoch's, so nothing was restored"


def test_restore_best_false_leaves_the_last_epochs_weights_in_the_policy() -> None:
    """Keeps the epoch the loop stopped on when the restore is declined, which is the flag's other side.

    Measured on the same fixture and seed as the test above: the weights the run ends with are the last epoch's and not
    the best epoch's, which is the difference the flag makes and would be invisible in a report alone.
    """
    train, validation = _restore_fixture()
    policy = _policy(train)
    snapshots: dict[int, dict[str, torch.Tensor]] = {}

    def snapshot(epoch: EpochReport) -> None:
        """Records the weights the policy ends the epoch with."""
        snapshots[epoch.epoch] = {name: value.detach().clone() for name, value in policy.state_dict().items()}

    report = fit(
        policy,
        train,
        validation,
        epochs=_RESTORE_EPOCHS,
        batch_size=_BATCH,
        device="cpu",
        seed=5,
        learning_rate=_LEARNING_RATE,
        restore_best=False,
        log=snapshot,
    )
    last = report.epochs[-1].epoch
    assert report.best_epoch <= 5, "the fixture has to make the best epoch an early one"
    assert report.best_epoch != last
    for name, value in policy.state_dict().items():
        assert torch.equal(value, snapshots[last][name]), name
    assert any(
        not torch.equal(value, snapshots[report.best_epoch][name]) for name, value in policy.state_dict().items()
    ), "the last epoch's weights are the best epoch's, so the contrast proves nothing"


def test_the_snapshot_callback_hands_over_both_epochs_weights() -> None:
    """The two checkpoints a run is asked for, handed over while both still exist.

    The last epoch's weights are gone the moment the loop restores the best over them, so the loop hands both sets over
    first - and each set is the epoch it says it is. Measured on the same fixture and seed as the two tests above: the
    best epoch is not the last, and the policy is left holding the best.
    """
    train, validation = _restore_fixture()
    policy = _policy(train)
    handed: dict[str, dict[str, torch.Tensor]] = {}
    per_epoch: dict[int, dict[str, torch.Tensor]] = {}

    def log(epoch: EpochReport) -> None:
        """Records the weights the policy ends the epoch with."""
        per_epoch[epoch.epoch] = {name: value.detach().clone() for name, value in policy.state_dict().items()}

    report = fit(
        policy,
        train,
        validation,
        epochs=_RESTORE_EPOCHS,
        batch_size=_BATCH,
        device="cpu",
        seed=5,
        learning_rate=_LEARNING_RATE,
        log=log,
        snapshot=lambda kind, weights: handed.__setitem__(kind, weights),
    )
    last = report.epochs[-1].epoch
    assert set(handed) == {"best", "last"}
    assert report.best_epoch != last, "the fixture has to make the best epoch an early one"
    for name, value in handed["last"].items():
        assert torch.equal(value, per_epoch[last][name]), f"last epoch: {name}"
    for name, value in handed["best"].items():
        assert torch.equal(value, per_epoch[report.best_epoch][name]), f"best epoch: {name}"
    # And the policy itself holds the best, which is the model `policy.pt` is written from.
    for name, value in policy.state_dict().items():
        assert torch.equal(value, handed["best"][name]), name


def test_the_snapshot_callback_hands_over_one_weight_set_without_a_validation_half() -> None:
    """Without a held-out half the last epoch *is* the best, so there is no second weight set to hand over."""
    samples = _samples(episodes=4, frames=8)
    handed: dict[str, dict[str, torch.Tensor]] = {}

    report = fit(
        _policy(samples),
        samples,
        None,
        epochs=2,
        batch_size=_BATCH,
        device="cpu",
        seed=0,
        snapshot=lambda kind, weights: handed.__setitem__(kind, weights),
    )
    assert set(handed) == {"last"}
    assert report.best_validation_loss is None
    assert report.best_epoch == len(report.epochs)
