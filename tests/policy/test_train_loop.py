"""The loop's own contract: the terms a report is made of, the history it keeps, the runs it refuses, its norm.

What `fit` refuses and what it reports are one contract — a refusal that silently corrects an argument and a
report whose terms the loop named itself are the same failure seen twice — so the cases here are the ones about
the loop itself. The epoch it restores is `test_train_epochs.py`, and the file it writes is
`test_train_checkpoint.py`.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch

from policy.data import Samples
from policy.train import EpochReport, fit

from _train_scene import _BATCH, _CHUNK, _policy, _samples


# ---------------------------------------------------------------------------- the loop is the model's


class _TermsModel(torch.nn.Module):
    """A model whose objective is not ACT's: it answers a loss dictionary with a term of its own.

    The loop is one loop for every model, so the only thing that tells it what a loss is made of is the model. This one
    reports a single term named ``custom``, and a report that still says ``l1``/``kl`` would be one the loop filled in
    from an assumption about which model it was handed.
    """

    def __init__(self, samples: Samples) -> None:
        super().__init__()
        self.head = torch.nn.Linear(samples.observation_dim, samples.chunk_size * samples.action_dim)
        self.chunk_size = samples.chunk_size
        self.action_dim = samples.action_dim
        self.cameras: tuple[str, ...] = ()
        self.sensor_groups: tuple[str, ...] = ()
        self.config = SimpleNamespace(cameras=())

    def forward(self, observation, sensed=None, actions=None, is_pad=None):
        """Answers the chunk, or an objective over it whose one term is named ``custom``."""
        prediction = self.head(observation["policy"]).reshape(-1, self.chunk_size, self.action_dim)
        if actions is None:
            return prediction
        error = (prediction - actions).abs().mean()
        return {"loss": error, "custom": error.detach()}


def test_the_loop_reports_the_terms_the_model_names() -> None:
    """A report is the model's own: the loop neither supplies a term nor assumes one exists.

    The two models this repository has do not report the same terms, and the point of the report is that a claim about a
    run can name the number it is about. So the loop passes through what it was given - here one term, called what the
    model called it - and the serialised history carries the same names.
    """
    samples = _samples(episodes=4, frames=8)
    report = fit(_TermsModel(samples), samples, epochs=1, batch_size=_BATCH, device="cpu", seed=0)
    assert set(report.last.train_terms) == {"custom"}
    assert report.last.train_terms["custom"] > 0.0
    history = report.to_dict()["history"][0]
    assert set(history["train_terms"]) == {"custom"}
    assert history["train_terms"]["custom"] == pytest.approx(report.last.train_terms["custom"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_evaluate_reports_the_same_error_on_a_device_as_on_the_cpu() -> None:
    """The measurement's arithmetic follows the device, so a GPU run reports a number rather than a device mismatch.

    The two devices are **not** bit-identical and are not asserted to be: a seven-layer float32 transformer accumulates
    its reductions in a different order on each, and which kernel a given matmul takes depends on the workspace a busy
    card can offer. Measured on these weights: up to **8.9e-05** relative difference between the two reports, varying
    run to run with the available memory. What is asserted is that the two agree to within a thousandth - three orders
    of magnitude tighter than the difference a *wrong* device would produce, which is not a number but an exception.
    """
    from policy.train import evaluate

    samples = _samples(episodes=4, frames=8)
    policy = _policy(samples)
    cpu = evaluate(policy, samples, chunk_size=_CHUNK, batch_size=_BATCH, device="cpu")
    gpu = evaluate(policy, samples, chunk_size=_CHUNK, batch_size=_BATCH, device="cuda:0")
    assert set(gpu["per_channel"]) == set(cpu["per_channel"])
    for name, value in gpu["per_channel"].items():
        assert value == pytest.approx(cpu["per_channel"][name], rel=1e-3), name
    assert gpu["frames"] == cpu["frames"] == samples.num_frames
    assert gpu["unit"] == cpu["unit"]


# ---------------------------------------------------------------------------- the history


def test_the_history_holds_one_epoch_report_per_epoch_and_is_json_able() -> None:
    """Keeps one report per epoch, because a history that keeps only the best hides how far a run drifted."""
    train, validation = _samples(episodes=4, frames=8).split(validation_fraction=0.5, seed=6)
    report = fit(_policy(train), train, validation, epochs=3, batch_size=8, device="cpu", seed=0)
    assert len(report.epochs) == 3
    assert [epoch.epoch for epoch in report.epochs] == [1, 2, 3]
    assert all(isinstance(epoch, EpochReport) for epoch in report.epochs)
    expected_steps = math.ceil(train.num_frames / 8)
    assert [epoch.steps for epoch in report.epochs] == [expected_steps] * 3
    assert report.last is report.epochs[-1]
    decoded = json.loads(json.dumps(report.to_dict()))
    assert [entry["epoch"] for entry in decoded["history"]] == [1, 2, 3]
    assert decoded["batch_size"] == 8
    assert decoded["device"] == "cpu"


def test_a_run_with_no_validation_half_reports_no_validation_loss() -> None:
    """A field named for a held-out measurement holds one or holds nothing, never a training loss under that name."""
    samples = _samples(episodes=4, frames=8)
    train, validation = samples.split(validation_fraction=0.0, seed=6)
    report = fit(_policy(train), train, validation, epochs=3, batch_size=8, device="cpu", seed=0)
    assert validation.num_frames == 0, "the fixture has to have an empty validation half for this to mean anything"
    assert all(epoch.validation_loss is None for epoch in report.epochs)
    assert report.best_validation_loss is None
    assert report.best_epoch == len(report.epochs), "every epoch is the best of the ones that were measured"
    assert report.validation_frames == 0
    assert json.loads(json.dumps(report.to_dict()))["best_validation_loss"] is None


# ---------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("epochs", [0, -1])
def test_fit_refuses_a_run_that_trains_for_no_epoch(epochs) -> None:
    """Refuses a run with no epoch, which has no report to hand back and no weights it could call best."""
    samples = _samples(episodes=2, frames=4)
    with pytest.raises(ValueError) as error:
        fit(_policy(samples), samples, epochs=epochs, device="cpu")
    assert "at least one epoch" in str(error.value)


@pytest.mark.parametrize("chunk_size", [0, -3])
def test_fit_refuses_a_chunk_of_no_actions(chunk_size) -> None:
    """Refuses a chunk of no actions, which would make the loss a mean over nothing at all."""
    samples = _samples(episodes=2, frames=4)
    with pytest.raises(ValueError) as error:
        fit(_policy(samples), samples, epochs=1, chunk_size=chunk_size, device="cpu")
    assert "at least one action" in str(error.value)


@pytest.mark.parametrize("device", ["cuda", "cuda:99"])
def test_fit_refuses_a_cuda_device_the_machine_does_not_have(device, monkeypatch) -> None:
    """Refuses a CUDA device the machine does not have, rather than silently falling back to the CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    samples = _samples(episodes=2, frames=4)
    with pytest.raises(ValueError) as error:
        fit(_policy(samples), samples, epochs=1, device=device)
    message = str(error.value)
    assert device in message
    assert "cpu" in message, "the refusal has to say what to ask for instead"


# ---------------------------------------------------------------------------- the gradient norm


def test_the_gradient_norm_is_recorded_and_finite() -> None:
    """Records the largest gradient norm and checks it is finite, since nothing clips it."""
    samples = _samples(episodes=2, frames=8)
    report = fit(_policy(samples), samples, epochs=2, batch_size=8, device="cpu", seed=0)
    assert report.last.gradient_norm > 0.0
    assert math.isfinite(report.last.gradient_norm)
