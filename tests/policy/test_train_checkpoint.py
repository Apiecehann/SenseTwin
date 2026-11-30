"""``policy.checkpoint``: the round trip, the weights the writer takes, and the gates that refuse a file.

Each refusal below reads the field it names, because a gate that is skipped is only visible in the policy the load
returns. The policy these cases round trip is the tier's own scene, built in `_train_scene.py`.
"""

from __future__ import annotations

import pickle

import pytest
import torch

from policy.act import ACTPolicy
from policy.checkpoint import (
    FORMAT,
    CheckpointIdentity,
    CheckpointMismatch,
    load_checkpoint,
    load_policy,
    save_checkpoint,
)
from policy.data import Samples
from policy.train import fit

from _train_scene import _BATCH, _policy, _samples


# ---------------------------------------------------------------------------- checkpoints


def _trained(samples: Samples, *, epochs: int = 2) -> ACTPolicy:
    """Returns a policy fitted for a couple of epochs, which is all a checkpoint round trip needs."""
    policy = _policy(samples)
    fit(policy, samples, epochs=epochs, batch_size=_BATCH, device="cpu", seed=0, restore_best=False)
    return policy


def _identity(samples: Samples) -> CheckpointIdentity:
    """Returns the identity record of a checkpoint trained on *samples*."""
    return CheckpointIdentity(
        spec_hash="task-spec-1",
        task_id="task-1",
        groups=("policy",),
        observation_names=samples.observation_names,
        action_names=samples.action_names,
        space=samples.space,
        representation=samples.representation,
        chunk_size=samples.chunk_size,
        fps=samples.fps,
    )


def test_a_trained_policy_round_trips_through_its_checkpoint(tmp_path) -> None:
    """Round trips a trained policy through its checkpoint: weights, shape, names, identity and chunks."""
    samples = _samples(episodes=4, frames=8)
    policy = _trained(samples)
    identity = _identity(samples)
    path = save_checkpoint(tmp_path / "policy.pt", policy, identity=identity, dataset={"source": "synthetic"})
    payload = load_checkpoint(path)
    assert CheckpointIdentity.from_dict(payload["identity"]) == identity
    assert payload["dataset"] == {"source": "synthetic"}
    assert payload["format"] == FORMAT
    loaded = load_policy(path)
    assert loaded.config == policy.config
    assert loaded.groups == policy.groups
    assert loaded.observation_names == policy.observation_names
    assert loaded.action_names == policy.action_names
    for name, value in policy.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name
    torch.manual_seed(11)
    observation = {"policy": torch.randn(2, samples.observation_dim)}
    assert torch.equal(policy.act(observation), loaded.act(observation))


def test_a_checkpoint_holds_the_weights_it_was_handed_rather_than_the_policy_s(tmp_path) -> None:
    """The second epoch's file: the writer takes the weights, so the caller keeps the policy it just restored.

    A run that keeps both epochs cannot load the last epoch's weights into the policy to save them - that is the policy
    the report calls best, and the model an evaluation is about to run - so the weights go to the writer instead.
    """
    samples = _samples(episodes=4, frames=8)
    policy = _trained(samples)
    other = {name: torch.full_like(value, 0.25) for name, value in policy.state_dict().items()}
    path = save_checkpoint(tmp_path / "policy_last.pt", policy, identity=_identity(samples), weights=other)

    payload = load_checkpoint(path)
    for name, value in payload["weights"].items():
        assert torch.equal(value, other[name]), name
    loaded = load_policy(path)
    assert any(
        not torch.equal(value, policy.state_dict()[name]) for name, value in loaded.state_dict().items()
    ), "the file holds the policy's own weights, so handing weights over proves nothing"
    for name, value in other.items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_load_policy_refuses_a_checkpoint_recorded_against_another_task_spec(tmp_path) -> None:
    """Refuses a checkpoint recorded against another spec hash, which is a policy for another task."""
    samples = _samples(episodes=4, frames=8)
    path = save_checkpoint(tmp_path / "policy.pt", _trained(samples), identity=_identity(samples))
    with pytest.raises(CheckpointMismatch) as error:
        load_policy(path, spec_hash="another-spec")
    assert error.value.field == "spec_hash"
    assert "spec_hash" in str(error.value)


def test_load_policy_refuses_a_run_that_declares_other_groups(tmp_path) -> None:
    """Refuses a run that declares other groups, which the same input width would never catch."""
    samples = _samples(episodes=4, frames=8)
    path = save_checkpoint(tmp_path / "policy.pt", _trained(samples), identity=_identity(samples))
    with pytest.raises(CheckpointMismatch) as error:
        load_policy(path, groups=("policy", "privileged"))
    assert error.value.field == "groups"
    assert "groups" in str(error.value)


def test_load_policy_does_not_refuse_a_checkpoint_that_recorded_no_spec_hash(tmp_path) -> None:
    """Loads a checkpoint whose spec hash is empty, because an empty record says nothing about the task."""
    samples = _samples(episodes=4, frames=8)
    anonymous = CheckpointIdentity(groups=("policy",))
    path = save_checkpoint(tmp_path / "policy.pt", _trained(samples), identity=anonymous)
    loaded = load_policy(path, spec_hash="a-task-this-checkpoint-never-saw")
    assert loaded.groups == ("policy",)
    assert loaded.observation_names == samples.observation_names


def test_load_checkpoint_refuses_a_file_that_is_not_a_checkpoint(tmp_path) -> None:
    """Refuses a torch archive that is not a checkpoint, naming the format field it disagrees on."""
    path = tmp_path / "other.pt"
    torch.save({"hello": 1}, path)
    with pytest.raises(CheckpointMismatch) as error:
        load_checkpoint(path)
    assert error.value.field == "format"
    assert "format" in str(error.value)


def test_load_checkpoint_refuses_a_path_that_does_not_exist(tmp_path) -> None:
    """Refuses a path that does not exist, naming it rather than failing somewhere inside torch."""
    with pytest.raises(CheckpointMismatch) as error:
        load_checkpoint(tmp_path / "absent.pt")
    assert error.value.field == "path"
    assert "absent.pt" in str(error.value)


def test_load_checkpoint_is_weights_only_by_default(tmp_path) -> None:
    """Loads weights only by default, so a pickled callable is refused and the same file loads the other way.

    The file is a well-formed checkpoint by every other measure - it carries the format string and the three required
    keys - so the only thing that refuses it is ``weights_only``, which ``torch.load`` reports as a
    ``pickle.UnpicklingError``. Loading it the other way is what the test measures the default against, and it does
    return the callable.
    """
    path = tmp_path / "evil.pt"
    torch.save({"format": FORMAT, "config": {}, "normalizer": {}, "weights": {}, "evil": print}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)
    payload = load_checkpoint(path, weights_only=False)
    assert payload["evil"] is print
    assert payload["format"] == FORMAT
