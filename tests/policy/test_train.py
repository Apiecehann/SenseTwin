"""``policy.train`` and ``policy.checkpoint``: that the loop learns, keeps the best epoch, and refuses the rest.

**Why this file exists.** The training loop and its checkpoint are the two places where a run's numbers acquire their
meaning, and both can be wrong while producing a plausible loss curve: a loop that never moves the weights reports a
history, a loop that restores the *last* epoch while reporting the *best* one writes a checkpoint nobody can tell from
a correct one, and a checkpoint that skips a gate loads a policy for another task and answers actions of the right
shape. So the properties below are measured rather than asserted structurally - the loss is compared with the loss a
policy answering the training mean would score, the restored weights are compared with the weights captured at the end
of the best epoch, and the gates are read off the field they name.

**The learning task is deterministic on purpose.** The dataset's action is the observation's first three channels
repeated along the chunk, so the task is learnable by a single-layer model and the only alternative is the mean; the
observation's other two channels are per-frame noise, so predicting the mean is a real competitor rather than a straw
man. Everything is on the CPU with ``dropout=0.0``, so a seeded run is reproducible to the bit and the checkpoint's
"same observation, same chunk" claim can be asserted with ``torch.equal``.

**The two measured numbers of the learning test are in its docstring** (see
:func:`test_a_tiny_act_learns_a_deterministic_mapping_below_the_mean_predictor`), because "it learns" is a measurement
and not a property a shape can show.

**What this file holds, and where the rest went.** ``tests/policy/test_diffusion.py`` imports ``_BATCH``,
``_CHUNK`` and ``_samples`` from this path, so those three stay importable here, re-exported from
``tests/policy/_train_scene.py`` — which is also the robot, the episodes, the samples and the tiny ACT every
case in this tier is built from. The rest is split by subject: ``test_train_loop.py`` (what a report is made
of, the history, the refusals and the gradient norm), ``test_train_epochs.py`` (the best epoch and the
snapshot callback), ``test_train_checkpoint.py`` (the checkpoint and its gates) and ``test_train_visual.py``
(the image path). The headline measurement below stays here, because the docstring above is about it.
"""

from __future__ import annotations

from policy.data import Samples
from policy.normalize import Normalizer
from policy.train import fit

# ``_BATCH``, ``_CHUNK`` and ``_samples`` are attributes of this module on purpose: `tests/policy/test_diffusion.py`
# imports those three names from this path, and it is the only module here that imports another test module.
from _train_scene import _BATCH, _CHUNK, _LEARNING_RATE, _policy, _samples, _TRAIN_EPOCHS


def _mean_predictor_l1(samples: Samples, normalizer: Normalizer, *, chunk_size: int, batch_size: int) -> float:
    """Returns the L1 a policy answering the mean of the training chunks would score, measured the loss's own way.

    The mean is taken over the gathered, unpadded entries rather than over the frames, because that is the population
    the training loss averages over; the constant that minimises the L1 against them is their mean.
    """
    total = 0.0
    count = 0
    for batch in samples.chunks(batch_size, chunk_size, shuffle=False):
        target = normalizer.normalize_action(batch.action)
        valid = (~batch.is_pad).unsqueeze(-1).to(target.dtype)
        total += float((target * valid).sum())
        count += int(valid.sum()) * int(target.shape[-1])
    mean = total / count
    deviation = 0.0
    for batch in samples.chunks(batch_size, chunk_size, shuffle=False):
        target = normalizer.normalize_action(batch.action)
        valid = (~batch.is_pad).unsqueeze(-1).to(target.dtype)
        deviation += float(((target - mean).abs() * valid).sum())
    return deviation / count


# ---------------------------------------------------------------------------- it learns


def test_a_tiny_act_learns_a_deterministic_mapping_below_the_mean_predictor() -> None:
    """Trains a tiny ACT on a deterministic mapping, against the first epoch and against the mean predictor.

    Measured on this fixture, in the normalised units the loss is reported in: the first epoch's training L1 is 0.882,
    the last epoch's is 0.056, and a policy answering the training chunks' mean scores 0.789. The mean is the number
    that matters - a loop can lower its loss by shrinking towards it without learning anything - and the last epoch is
    **14.1 times** below the mean and **15.8 times** below the first epoch, so the fall is the task being learned and
    not the loss being shrunk.
    """
    samples = _samples()
    policy = _policy(samples)
    baseline = _mean_predictor_l1(samples, policy.normalizer, chunk_size=_CHUNK, batch_size=_BATCH)
    report = fit(
        policy,
        samples,
        epochs=_TRAIN_EPOCHS,
        batch_size=_BATCH,
        device="cpu",
        seed=0,
        learning_rate=_LEARNING_RATE,
        restore_best=False,
    )
    first = report.epochs[0].train_terms["l1"]
    final = report.last.train_terms["l1"]
    assert final < 0.5 * first, f"first epoch {first:.3f}, last epoch {final:.3f}"
    assert final < 0.5 * baseline, f"mean predictor {baseline:.3f}, last epoch {final:.3f}"
    assert set(report.last.train_terms) == {"l1", "kl"}, "the terms are the model's own, not the loop's"
