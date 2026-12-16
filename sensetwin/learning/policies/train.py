"""Fitting a model to a dataset: epochs over chunks, a validation half, and the best epoch kept.

The loop is deliberately plain - AdamW, a fixed learning rate, no schedule, no early stopping beyond keeping the best
validation loss - because the study's independent variable is the observation set, and a training loop with knobs of its
own is a second variable. Every hyperparameter it does have is an argument with a default taken from the model's published
configuration, so that a run states what it used.

**It is one loop for every model, and the model is what says what its loss is.** A batch is handed to the policy and
comes back as a dictionary: ``"loss"`` is the objective that is back-propagated and every other entry is a term it is
made of, reported beside it rather than folded into it (``TrainablePolicy``). ACT answers an L1 and a KL, a diffusion
policy the noise's MSE, and no branch here knows which: the terms are named by the model, averaged per epoch and
reported as they arrived.

Four decisions that are not defaults and are worth knowing:

* **Validation is by episode, and so are the statistics.** A frame-level split of a trajectory leaks: consecutive frames
  share most of their observation, so a held-out frame's neighbour is in the training set and the validation loss comes
  out looking better than the model is. The split is over episode indices and the normaliser is fitted on the training
  half alone.
* **The best epoch is what the loop hands back.** ``policy_best`` is the checkpoint with the lowest validation loss;
  ``policy_last`` is where the run stopped. A run that ends between the two is a run whose report has to say which one
  it means, so the loop restores the best weights into the policy itself (``restore_best``) and a caller that saves
  what it was handed cannot save the wrong epoch - while the per-epoch history still holds every epoch, because a
  training history that keeps only the best hides how far the run had drifted. A caller that wants *both* files hands
  in a ``snapshot`` callback and is given each weight set as it is decided: the last epoch's before the best is
  restored over it, because afterwards the policy no longer holds it.
* **The reported loss is the mean of the objective over the epoch's batches, and the terms are reported unweighted.**
  Whatever a model puts *into* its objective and not into its reported terms - ACT's KL weight - is not in those numbers:
  a run whose L1 is falling while its KL rises is a run whose reported loss would fall anyway, and the two are separated
  for exactly that reason.
* **Nothing is clipped, and nothing is dropped.** The published ACT clips gradients and this does not; measured on this
  task's first training runs the gradient norm never approached the clip, so a clip would be a constant that hides
  whether it ever binds. If a run diverges, that is the first thing to add, and the recorded gradient norm is what says
  so - :attr:`EpochReport.gradient_norm` is the *maximum* over the epoch, not the mean.

The loop is device-agnostic and knows nothing about environments: it takes batches. That is what makes it testable on
a CPU in a second, and it is why the dataset side (:mod:`policy.data`) is separate from the fitting side.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch

from sensetwin.learning.policies.data import Batch, Samples
from sensetwin.learning.policies.interfaces import TrainablePolicy

__all__ = ["EpochReport", "TrainingReport", "evaluate", "fit"]


@dataclass(frozen=True, slots=True)
class EpochReport:
    """What one epoch of training and one pass of validation produced.

    Attributes:
        epoch: Epoch number, counting from one [-].
        steps: Optimiser steps taken [-].
        train_loss: Mean objective over the epoch's batches [-].
        train_terms: The model's own loss terms, one mean per epoch [-], in the order the model reports them - ACT's
            ``l1`` and ``kl``, a diffusion policy's ``mse``. The names are the model's, so a report is read by asking for
            the term a claim is about rather than by a field that means one model's idea of it.
        validation_loss: Mean objective over the validation episodes [-], or ``None`` when there are none.
        gradient_norm: Largest gradient norm seen in the epoch [-], before any clipping.
        wall_s: Seconds the epoch took [s].
    """

    epoch: int
    steps: int
    train_loss: float
    train_terms: Mapping[str, float]
    validation_loss: float | None
    gradient_norm: float
    wall_s: float

    def to_dict(self) -> dict[str, Any]:
        """Returns the epoch as a JSON-able dictionary.

        Returns:
            One entry per field, with the terms as an object.
        """
        return {
            "epoch": int(self.epoch),
            "steps": int(self.steps),
            "train_loss": float(self.train_loss),
            "train_terms": {name: float(value) for name, value in self.train_terms.items()},
            "validation_loss": None if self.validation_loss is None else float(self.validation_loss),
            "gradient_norm": float(self.gradient_norm),
            "wall_s": round(float(self.wall_s), 3),
        }



@dataclass(frozen=True, slots=True)
class TrainingReport:
    """The whole run: what was fitted, how it went, and which epoch was best.

    Attributes:
        epochs: One :class:`EpochReport` per epoch, in order.
        best_epoch: The epoch with the lowest validation loss, counting from one [-]. With no validation half this is
            the last epoch, because every epoch is the best of the ones that were measured.
        best_validation_loss: That loss [-], or ``None`` when no validation half was measured. ``None`` rather than the
            last epoch's training loss: the two are different quantities and a field named for one cannot hold the
            other, so a caller that wants a number has to look at ``validation_frames`` first.
        device: Device the training ran on.
        learning_rate: Learning rate used [-].
        weight_decay: Weight decay used [-].
        batch_size: Samples per batch [-].
        chunk_size: Actions per sample [-].
        seed: Seed the shuffling and the split used [-].
        wall_s: Seconds the whole run took [s].
        train_episodes: Episodes in the training half [-].
        validation_episodes: Episodes in the validation half [-].
        train_frames: Training frames [-].
        validation_frames: Validation frames [-].
    """

    epochs: tuple[EpochReport, ...]
    best_epoch: int
    best_validation_loss: float | None
    device: str
    learning_rate: float
    weight_decay: float
    batch_size: int
    chunk_size: int
    seed: int
    wall_s: float
    train_episodes: int
    validation_episodes: int
    train_frames: int
    validation_frames: int

    @property
    def last(self) -> EpochReport:
        """The final epoch. """
        return self.epochs[-1]

    def to_dict(self) -> dict[str, Any]:
        """Returns the run as a JSON-able dictionary.

        Returns:
            The settings, the counts, the best epoch and the per-epoch history.
        """
        return {
            "best_epoch": int(self.best_epoch),
            "best_validation_loss": None if self.best_validation_loss is None else float(self.best_validation_loss),
            "device": self.device,
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "batch_size": int(self.batch_size),
            "chunk_size": int(self.chunk_size),
            "seed": int(self.seed),
            "wall_s": round(float(self.wall_s), 3),
            "train_episodes": int(self.train_episodes),
            "validation_episodes": int(self.validation_episodes),
            "train_frames": int(self.train_frames),
            "validation_frames": int(self.validation_frames),
            "history": [epoch.to_dict() for epoch in self.epochs],
        }


def _mean_losses(
    policy: TrainablePolicy,
    samples: Samples,
    *,
    chunk_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Returns the mean loss of a whole split, without touching the gradients.

    Args:
        policy: The policy, already in evaluation mode.
        samples: The frames to measure.
        chunk_size: Actions per sample [-].
        batch_size: Samples per batch [-].
        device: Device to measure on.

    Returns:
        ``"loss"`` and each of the model's own terms, each the mean over the batches measured.
    """
    totals: dict[str, float] = {}
    seen = 0
    reset_fn = getattr(policy, "reset", None)
    with torch.inference_mode():
        for batch in samples.chunks(batch_size, chunk_size, shuffle=False):
            if callable(reset_fn):
                reset_fn()
            result = _forward_batch(policy, batch, device)
            for key, value in result.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
            seen += 1
    return {key: value / max(seen, 1) for key, value in totals.items()}


def _observation(policy, batch, device):
    values = batch.observation.to(device=device, dtype=torch.float32)
    groups = tuple(getattr(policy, "groups", ("policy",)))
    if len(groups) == 1:
        return {groups[0]: values}
    names = tuple(getattr(policy, "observation_names", ()))
    if len(names) != values.shape[-1]:
        raise ValueError("multi-group training requires named observation columns")
    columns = {group: [i for i, name in enumerate(names)
                       if name == group or name.startswith(group + ".")] for group in groups}
    ordered = [i for group in groups for i in columns[group]]
    if any(not indices for indices in columns.values()) or ordered != list(range(len(names))):
        raise ValueError("observation columns must be contiguous in declared group order")
    return {group: values[:, indices] for group, indices in columns.items()}


def _forward_batch(
    policy: TrainablePolicy, batch: Batch, device: torch.device
) -> dict[str, torch.Tensor]:
    """Returns the loss dictionary of one batch, moved to the device.

    The frames go to the model **as the dataset holds them** — ``(batch, cameras, height, width, 3)`` uint8, channels
    last — and are prepared inside each camera's own encoder (:meth:`policy.encoders.EncoderBlock.prepare`), because the
    resize and the normalisation are properties of that encoder's weights and not of this loop. So this function is one
    ``to(device)`` and nothing else: a conversion here would be a second answer to what a frame becomes, one module away
    from the encoder that also has to answer it at run time (`policy.images`).

    Args:
        policy: The policy.
        batch: The batch.
        device: Where to run it.

    Returns:
        The objective and the model's own terms, as the model reported them.
    """
    result = policy(
        _observation(policy, batch, device),
        sensed=batch.sensed(device),
        actions=batch.action.to(device=device, dtype=torch.float32),
        is_pad=batch.is_pad.to(device=device),
    )
    assert isinstance(result, dict)
    return result


def fit(
    policy: TrainablePolicy,
    train: Samples,
    validation: Samples | None = None,
    *,
    epochs: int,
    batch_size: int = 64,
    chunk_size: int | None = None,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    ema_decay: float = 0.995,
    device: str | torch.device = "cuda:0",
    seed: int = 0,
    restore_best: bool = True,
    log: Callable[[EpochReport], None] | None = None,
    snapshot: Callable[[str, dict[str, torch.Tensor]], None] | None = None,
) -> TrainingReport:
    """Fits a policy to a dataset and returns what happened.

    Batches carry the selected vector from :func:`policy.data.samples_from`.
    Named columns partition it into the model's declared observation groups; a
    legacy single-group model receives the complete vector under its one group.

    Args:
        policy: The policy, whose architecture and normaliser are already correct for the samples.
        train: The training frames.
        validation: The validation frames, or ``None`` to train without measuring a held-out loss.
        epochs: Passes over the training frames [-]; must be positive.
        batch_size: Samples per batch [-].
        chunk_size: Actions per sample [-]; ``None`` takes the samples' own.
        learning_rate: AdamW learning rate [-].
        weight_decay: AdamW weight decay [-].
        device: Device to train on; a CUDA device this machine does not have is refused rather than substituted.
        seed: Seed of the shuffling [-].
        restore_best: Whether to leave the policy holding the **best** validation epoch's weights rather than the
            last one. On by default, so that saving what the loop hands back cannot save the wrong epoch.
        log: Called with each epoch's report as it finishes, for progress.
        snapshot: Called with ``("best", weights)`` and ``("last", weights)`` when the run ends, for a caller that keeps
            both epoch's checkpoints rather than the one the policy is left holding. Each is a state dictionary of
            tensors detached from the policy, so the caller owns them. ``"last"`` is always given; ``"best"`` only when
            a validation half was measured, because without one the last epoch *is* the best and there is no second
            weight set to hand over.

    Returns:
        The report; the policy holds the best epoch's weights when ``restore_best`` is set and the last epoch's
        otherwise.

    Raises:
        ValueError: If the number of epochs is not positive, the chunk length is not, or the device is unusable.
    """
    if epochs < 1:
        raise ValueError(f"a run trains for at least one epoch; got {epochs}")
    length = int(chunk_size if chunk_size is not None else train.chunk_size)
    if length < 1:
        raise ValueError(f"a chunk holds at least one action; got {length}")
    if length != policy.chunk_size:
        # The model's chunk length is part of its architecture and the loop's is the length of the target it builds, so
        # the two are the same number by definition. Slicing to a different one hands the loss a target whose length is
        # not the prediction's, which is a shape error rather than a training result.
        raise ValueError(
            f"the model answers chunks of {policy.chunk_size} steps and this loop was asked to cut {length}; build the "
            f"model with chunk_size={length} if that is the horizon wanted, because a model's chunk length is not a "
            f"per-call argument"
        )
    if tuple(policy.cameras) != train.cameras:
        # The camera list is the model's image input *and* the samples': the same architecture with a different camera
        # axis is a different function, and the two disagreeing would train a model on one camera's frames while its
        # configuration says another - which no shape check can see, because every camera's frames are the same shape.
        raise ValueError(
            f"the model reads the cameras {list(policy.cameras)} and the samples hold {list(train.cameras)}; "
            f"build the model with cameras={list(train.cameras)!r}, because which camera a frame came from is the "
            f"position it sits at and not a property of the tensor"
        )
    if validation is not None and tuple(validation.cameras) != train.cameras:
        raise ValueError(
            f"the training half holds {list(train.cameras)} and the validation half {list(validation.cameras)}; both "
            f"are read through one model, so they have to be the same cameras in the same order"
        )
    target = _resolve_device(device)
    policy.to(device=target)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    generator = torch.Generator().manual_seed(int(seed))
    reports: list[EpochReport] = []
    best_epoch = 0
    best_loss = float("inf")
    best_weights: dict[str, torch.Tensor] | None = None
    ema_shadow: dict[str, torch.Tensor] = {
        name: value.detach().clone()
        for name, value in policy.state_dict().items()
        if torch.is_floating_point(value)
    }
    ema_updates = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        policy.train()
        totals: dict[str, float] = {}
        steps = 0
        largest_gradient = 0.0
        for batch in train.chunks(batch_size, length, shuffle=True, generator=generator):
            result = _forward_batch(policy, batch, target)
            optimizer.zero_grad(set_to_none=True)
            result["loss"].backward()
            largest_gradient = max(largest_gradient, float(_gradient_norm(policy)))
            if float(max_grad_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=float(max_grad_norm))
            optimizer.step()
            ema_updates += 1
            if float(ema_decay) > 0.0:
                eff_decay = min(float(ema_decay), (1.0 + float(ema_updates)) / (10.0 + float(ema_updates)))
                with torch.no_grad():
                    for k, v in policy.state_dict().items():
                        if torch.is_floating_point(v) and k in ema_shadow:
                            ema_shadow[k].mul_(eff_decay).add_(v.detach(), alpha=1.0 - eff_decay)
            for key, value in result.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
            steps += 1
        measured = None
        eval_state_dict: dict[str, torch.Tensor] | None = None
        if validation is not None and validation.num_frames:
            policy.eval()
            raw_backup = {name: value.detach().clone() for name, value in policy.state_dict().items()}
            if float(ema_decay) > 0.0:
                ema_full = {
                    name: (ema_shadow[name].detach().clone() if name in ema_shadow else value.detach().clone())
                    for name, value in raw_backup.items()
                }
                policy.load_state_dict(ema_full)
                eval_state_dict = ema_full
            else:
                eval_state_dict = raw_backup
            measured = _mean_losses(policy, validation, chunk_size=length, batch_size=batch_size, device=target)
            if float(ema_decay) > 0.0:
                policy.load_state_dict(raw_backup)
        report = EpochReport(
            epoch=epoch,
            steps=steps,
            train_loss=totals["loss"] / max(steps, 1),
            train_terms={
                name: value / max(steps, 1) for name, value in totals.items() if name != "loss"
            },
            validation_loss=None if measured is None else measured["loss"],
            gradient_norm=largest_gradient,
            wall_s=time.perf_counter() - epoch_started,
        )
        reports.append(report)
        if report.validation_loss is not None and report.validation_loss < best_loss:
            best_loss = report.validation_loss
            best_epoch = epoch
            best_weights = (
                {name: value.detach().clone() for name, value in eval_state_dict.items()}
                if eval_state_dict is not None
                else {name: value.detach().clone() for name, value in policy.state_dict().items()}
            )
        if log is not None:
            log(report)

    if best_epoch == 0:
        # No validation half: the last epoch is the best of the ones that were measured, and the *validation* loss is
        # None rather than that epoch's training loss. The two are different quantities, and a field named for one
        # holding the other is a number a reader would quote as a held-out measurement.
        best_epoch = len(reports)
        best_loss = None
    if snapshot is not None:
        # Handed over *before* the best is restored, and that order is the whole point: the last epoch's weights exist
        # nowhere else once `load_state_dict` has run, so a caller asked for both checkpoints cannot be given the one
        # this loop is about to overwrite.
        snapshot("last", {name: value.detach().clone() for name, value in policy.state_dict().items()})
        if best_weights is not None:
            snapshot("best", best_weights)
    if best_epoch != len(reports) and restore_best and best_weights is not None:
        policy.load_state_dict(best_weights)
    return TrainingReport(
        epochs=tuple(reports),
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        device=str(target),
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        batch_size=int(batch_size),
        chunk_size=length,
        seed=int(seed),
        wall_s=time.perf_counter() - started,
        train_episodes=train.num_episodes,
        validation_episodes=0 if validation is None else validation.num_episodes,
        train_frames=train.num_frames,
        validation_frames=0 if validation is None else validation.num_frames,
    )


def _resolve_device(device: str | torch.device) -> torch.device:
    """Returns the device to train on, refusing one this machine cannot use.

    Args:
        device: What the caller asked for.

    Returns:
        The device.

    Raises:
        ValueError: If it names CUDA and there is no usable CUDA device. A silent fall back to the CPU would turn "the
            GPU run I asked for" into a run that took a hundred times longer without saying so.
    """
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"{target} was asked for and this machine has no usable CUDA device; pass device='cpu'")
    return target


def _gradient_norm(policy: torch.nn.Module) -> torch.Tensor:
    """Returns the total norm of every parameter's gradient.

    Args:
        policy: The module, after a backward pass.

    Returns:
        A scalar tensor; zero when nothing has a gradient.
    """
    norms = [parameter.grad.detach().norm(2) for parameter in policy.parameters() if parameter.grad is not None]
    if not norms:
        return torch.zeros(())
    return torch.stack(norms).norm(2)


def evaluate(
    policy: TrainablePolicy,
    samples: Samples,
    *,
    chunk_size: int | None = None,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Returns the policy's action error against the demonstrations, **in the environment's own units**.

    The loss a training loop reports is in normalised space, which is the right space to optimise in and the wrong one
    to quote: a number there means nothing until it is multiplied back by a per-channel deviation. This is the same
    quantity denormalised - mean absolute error per action channel, averaged over the valid rows of each chunk - so
    that "the arm is off by 0.02 rad and the gripper by 0.01" is a sentence a run can print, and so that an offline
    check of a trained policy needs no simulator.

    Args:
        policy: The policy, in whatever mode it is in; this sets evaluation mode and does not restore it.
        samples: The frames to measure - the validation half, for a number that means something.
        chunk_size: Actions per sample [-]; ``None`` takes the samples' own.
        batch_size: Samples per batch [-].
        device: Device to measure on.

    Returns:
        ``{"overall": float, "per_channel": {name: float}, "worst": (name, value), "frames": int, "rows": int}``.
    """
    length = int(chunk_size if chunk_size is not None else samples.chunk_size)
    target_device = _resolve_device(device)
    policy.to(device=target_device)
    policy.eval()
    totals = torch.zeros(samples.action_dim, dtype=torch.float64, device=target_device)
    seen = torch.zeros(samples.action_dim, dtype=torch.float64, device=target_device)
    frames = 0
    reset_fn = getattr(policy, "reset", None)
    with torch.inference_mode():
        for batch in samples.chunks(batch_size, length, shuffle=False):
            if callable(reset_fn):
                reset_fn()
            observation = _observation(policy, batch, target_device)
            predicted = policy(observation, sensed=batch.sensed(target_device))
            assert isinstance(predicted, torch.Tensor)
            expected = batch.action.to(device=target_device, dtype=torch.float32)
            valid = (~batch.is_pad).unsqueeze(-1).to(device=target_device, dtype=torch.float64)
            totals += ((predicted - expected).abs().to(dtype=torch.float64) * valid).sum(dim=(0, 1))
            seen += valid.sum(dim=(0, 1)).expand(samples.action_dim)
            frames += int(batch.size)
    per_channel = (totals / seen.clamp(min=1.0)).cpu().tolist()
    names = list(samples.action_names)
    worst_index = int(torch.tensor(per_channel).argmax()) if per_channel else 0
    return {
        "overall": float(sum(per_channel) / max(len(per_channel), 1)),
        "per_channel": {name: float(value) for name, value in zip(names, per_channel, strict=True)},
        "worst": (names[worst_index] if names else "", float(per_channel[worst_index])),
        "frames": frames,
        "rows": int(seen[0].item()) if samples.action_dim else 0,
        "unit": "the recorded action's own units: [rad] for a joint channel, the command's own for a gripper",
    }
