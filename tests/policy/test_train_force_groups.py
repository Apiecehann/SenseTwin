"""Multiple named vector groups must survive the complete fit/evaluate path."""
from dataclasses import replace
import math
import pytest
from policy.train import fit, evaluate
from _train_scene import _samples, _policy


def fixture():
    samples = _samples(episodes=3, frames=8)
    names = tuple(("force." + name.split(".", 1)[-1]) if i >= 4 else name
                  for i, name in enumerate(samples.observation_names))
    samples = replace(samples, observation_names=names)
    model = _policy(samples)
    model.groups = ("policy", "force")
    return samples, model


def test_force_columns_reach_fit_and_held_out_evaluation():
    samples, model = fixture()
    observed = []
    handle = model.register_forward_pre_hook(lambda _, args: observed.append(args[0]))
    report = fit(model, samples, epochs=1, batch_size=8, device="cpu", seed=42)
    result = evaluate(model, samples, batch_size=8, device="cpu")
    handle.remove()
    assert math.isfinite(report.last.train_loss)
    assert math.isfinite(result["overall"])
    assert result["frames"] == samples.num_frames
    assert all(tuple(row) == ("policy", "force") for row in observed)
    # Evaluation iterates in dataset order; independent named-column oracle.
    row = observed[-3]
    assert row["policy"].shape[-1] == 4
    assert row["force"].shape[-1] == samples.observation_dim - 4
    assert row["force"].equal(samples.observation[:8, 4:])


def test_interleaved_group_columns_are_refused():
    samples, model = fixture()
    names = list(model.observation_names)
    names[1], names[-1] = names[-1], names[1]
    model.observation_names = tuple(names)
    with pytest.raises(ValueError, match="contiguous"):
        fit(model, samples, epochs=1, batch_size=8, device="cpu")
