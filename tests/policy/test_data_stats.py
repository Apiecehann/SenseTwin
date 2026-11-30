"""The statistics and the summary: a subset's own normalizer and what the run record reports.

The normalizer is fitted over the training episodes alone, so no validation frame reaches a gradient, and the range
the demonstrations covered travels with it. The summary is the record a run writes down: the counts, the selected
channel names and the cameras that were read.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from policy.data import samples_from
from policy.normalize import MIN_STD, Normalizer

from _data_scene import _LENGTHS, _dataset, _samples


# ---------------------------------------------------------------------------- statistics and summary


def test_a_subsets_normalizer_is_the_subsets_own_statistics() -> None:
    """Fits the statistics over the training episodes alone, so no validation frame reaches a gradient.

    The fixture gives each episode its own value in a fourth channel, so the whole dataset's mean (1.75 over the four
    equal-length episodes) is not the mean of any two-episode half, and the two must differ observably.
    """
    samples = _samples((4, 4, 4, 4), per_episode=(0.0, 1.0, 2.0, 4.0))
    train, _ = samples.split(validation_fraction=0.5, seed=1)
    from_frames = Normalizer.from_arrays(train.observation.numpy(), train.action.numpy())
    subset = train.normalizer()
    assert torch.equal(subset.observation_mean, from_frames.observation_mean)
    assert torch.equal(subset.observation_std, from_frames.observation_std)
    assert not torch.equal(subset.observation_mean, samples.normalizer().observation_mean)
    assert float(samples.observation[:, 3].mean()) == pytest.approx(1.75)
    assert subset.observation_dim == train.observation_dim
    assert subset.action_dim == train.action_dim


def test_a_channel_that_never_moved_is_clamped_to_the_minimum_deviation() -> None:
    """Clamps a channel that never moved to MIN_STD, because its zero deviation is an infinity on the first batch."""
    samples = _samples(_LENGTHS)
    constant = replace(samples, observation=torch.zeros_like(samples.observation))
    assert float(constant.observation.std()) == 0.0, "the fixture has to be constant for the clamp to be the cause"
    normalizer = constant.normalizer()
    expected = torch.full((constant.observation_dim,), MIN_STD, dtype=torch.float32)
    assert torch.equal(normalizer.observation_std, expected)
    assert torch.equal(normalizer.observation_mean, torch.zeros(constant.observation_dim))


def test_the_statistics_carry_the_range_the_demonstrations_covered() -> None:
    """The range is part of the statistics, and a normaliser that was never fitted to an array states none.

    A sampler that has to bound its own estimate — a diffusion policy's, whose estimate at the noisiest step is divided
    by a thousandth — needs to know how large a demonstrated action was, and the span is per channel: a joint that moved
    a little and a gripper that moved a lot do not share one. The distinction the round trip has to keep is between "the
    range is unknown" and "the range is zero-wide", so a hand-built normaliser's ``None`` is asserted as well.
    """
    samples = _samples(_LENGTHS)
    normalizer = samples.normalizer()
    stated = normalizer.action_range
    assert stated is not None
    low, high = stated
    assert torch.equal(low, samples.action.amin(dim=0))
    assert torch.equal(high, samples.action.amax(dim=0))

    rebuilt = Normalizer.from_dict(normalizer.to_dict())
    assert rebuilt.action_range is not None
    assert torch.equal(rebuilt.action_range[0], low) and torch.equal(rebuilt.action_range[1], high)
    assert torch.equal(rebuilt.action_mean, normalizer.action_mean)

    plain = Normalizer(normalizer.observation_mean, normalizer.observation_std, normalizer.action_mean,
                       normalizer.action_std)
    assert plain.action_range is None, "a mean and a deviation describe a distribution, not a span"
    assert Normalizer.from_dict(plain.to_dict()).action_range is None
    with pytest.raises(ValueError, match="two ends"):
        Normalizer(normalizer.observation_mean, normalizer.observation_std, normalizer.action_mean,
                   normalizer.action_std, low)
    with pytest.raises(ValueError, match="at or below"):
        Normalizer(normalizer.observation_mean, normalizer.observation_std, normalizer.action_mean,
                   normalizer.action_std, high, low)


def test_summary_is_json_able_and_reports_the_counts_and_the_selected_names() -> None:
    """Encodes the summary as JSON and reports the counts and the selected channel names."""
    samples = samples_from(_dataset((6, 5, 4)), observation_keys=("policy.b", "policy.a"))
    summary = samples.summary()
    encoded = json.dumps(summary)
    assert "policy.b" in encoded
    assert summary["frames"] == 15
    assert summary["episodes"] == 3
    assert summary["observation_dim"] == 2
    assert summary["action_dim"] == 3
    assert summary["observation_names"] == ["policy.b", "policy.a"]
    assert summary["action_names"] == ["arm.j0", "arm.j1", "arm.grip"]
    assert summary["chunk_size"] == 3
    assert summary["fps"] == 30.0
    assert summary["space"] == "joint" and summary["representation"] == "absolute"
