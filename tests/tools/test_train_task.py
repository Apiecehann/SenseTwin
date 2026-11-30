"""The training tool: a written dataset in, one checkpoint out, and the refusals around it.

**Why this file exists.** `tools/train_task.py` is the middle of the three stages, and it is the one that touches
nothing but files: it reads a dataset through `export.readers`, turns it into frames and chunks, fits ACT and writes one
checkpoint. Every way it can be wrong is therefore reachable without a GPU - an observation key that selects no column, a
dataset whose actions are offsets rather than targets, a run record that does not name the dataset it came from - and a
wrong one produces a checkpoint that loads, answers chunks of the right shape and is for the wrong task. So the tool is
run here, end to end, on a two-episode synthetic dataset built by the exporter itself, at `hidden_dim` 8.

**What the chain of custody is checked as.** The dataset's `source` carries the spec hash and the task id of the run
that collected it, the checkpoint's `identity` carries them forward with the group list and the channel names, and
`load_policy` refuses a load whose spec hash or group list disagrees. The test below follows exactly that path, which is
what makes the three tools one pipeline rather than three commands.

**What lives where.** This file is the tool's own contract - a dataset in, a checkpoint out, the budget, the two
files it writes and the refusals around all of them. The fixtures every case here and in the files beside it shares
are in `_train_task_scene.py`; `test_train_task_model.py` holds which model is fitted and how a run states it, and
`test_train_task_sensors.py` holds what the model reads.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from export import ActionRepresentation
from policy import CheckpointMismatch, load_checkpoint, load_policy
from tools.train_task import groups_of, seed_everything

from _train_task_scene import (
    _ACTION,
    _OBSERVATION,
    _SPEC_HASH,
    _TASK_ID,
    _dataset,
    _run_dir,
    _train,
    _trapped,
)


def test_it_trains_and_writes_one_checkpoint_that_names_its_dataset(tmp_path: Path) -> None:
    """The whole tool: a dataset in, a run directory out, and the identity carrying the collector's spec hash."""
    assert _train(tmp_path, _dataset(tmp_path)) == 0
    run = _run_dir(tmp_path)
    for name in ("policy.pt", "history.json", "dataset.json", "model.json", "identity.json", "offline.json"):
        assert (run / name).exists(), f"a training run records {name}"

    identity = json.loads((run / "identity.json").read_text(encoding="utf-8"))
    assert identity["spec_hash"] == _SPEC_HASH
    assert identity["task_id"] == _TASK_ID
    assert identity["groups"] == ["policy"]
    assert identity["action_names"] == ["arm.j0", "arm.j1", "arm.gripper"]
    assert identity["space"] == "joint" and identity["representation"] == "absolute"

    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert len(history["history"]) == 2, "one report per epoch"
    assert history["history"][0]["epoch"] == 1
    assert np.isfinite(history["best_validation_loss"])

    offline = json.loads((run / "offline.json").read_text(encoding="utf-8"))
    assert set(offline["per_channel"]) == {"arm.j0", "arm.j1", "arm.gripper"}
    assert offline["worst"][0] in offline["per_channel"]
    assert all(np.isfinite(value) and value >= 0.0 for value in offline["per_channel"].values())


def test_the_checkpoint_loads_onto_the_task_it_was_trained_for(tmp_path: Path) -> None:
    """The checkpoint's own record is what a run is checked against, and the two gates refuse a mismatch."""
    assert _train(tmp_path, _dataset(tmp_path)) == 0
    checkpoint = _run_dir(tmp_path) / "policy.pt"

    policy = load_policy(checkpoint, spec_hash=_SPEC_HASH, groups=("policy",))
    assert policy.chunk_size == 4
    assert policy.config.observation_dim == _OBSERVATION
    assert policy.config.action_dim == _ACTION
    assert policy.groups == ("policy",)
    assert policy.observation_names[:2] == ("policy.joint_pos_rel.0", "policy.joint_pos_rel.1")

    with pytest.raises(CheckpointMismatch) as spec:
        load_policy(checkpoint, spec_hash="0123456789abcdef", groups=("policy",))
    assert "spec_hash" in str(spec.value)
    with pytest.raises(CheckpointMismatch) as groups:
        load_policy(checkpoint, spec_hash=_SPEC_HASH, groups=("policy", "privileged"))
    assert "groups" in str(groups.value)


def test_it_trains_on_one_term_of_the_observation_alone(tmp_path: Path) -> None:
    """``--observation`` is a prefix: a term trains on that term's columns and the checkpoint records them."""
    assert _train(tmp_path, _dataset(tmp_path), "--observation", "policy.joint_vel_rel") == 0

    identity = json.loads((_run_dir(tmp_path) / "identity.json").read_text(encoding="utf-8"))
    assert identity["observation_names"] == [
        "policy.joint_vel_rel.0",
        "policy.joint_vel_rel.1",
        "policy.joint_vel_rel.2",
    ], "a term is three columns, not the whole group"
    assert load_policy(_run_dir(tmp_path) / "policy.pt").config.observation_dim == 3


def test_it_refuses_a_dataset_that_does_not_exist(tmp_path: Path) -> None:
    """A path that is not a dataset is a usage error, before any run directory is written."""
    assert _train(tmp_path, tmp_path / "nowhere") == 3
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"


# ---------------------------------------------------------------------------- the budget


def test_a_step_budget_is_converted_against_the_training_half(tmp_path: Path) -> None:
    """``--steps`` states the budget in the unit two datasets are comparable at, and the run says what it landed on.

    The conversion is ``ceil(steps / ceil(train_frames / batch_size))``, and the run records all three numbers: the
    budget asked for, the steps one epoch costs and the steps it actually took.
    """
    assert _train(tmp_path, _dataset(tmp_path), budget=("--steps", "6")) == 0
    run = _run_dir(tmp_path)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    dataset = json.loads((run / "dataset.json").read_text(encoding="utf-8"))

    per_epoch = math.ceil(dataset["train"]["frames"] / 4)
    assert summary["steps_per_epoch"] == per_epoch
    assert summary["steps_requested"] == 6
    assert summary["epochs"] == math.ceil(6 / per_epoch)
    assert summary["steps"] == summary["epochs"] * per_epoch
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))["history"]
    assert len(history) == summary["epochs"] and all(entry["steps"] == per_epoch for entry in history)


def test_an_epoch_budget_and_a_step_budget_together_are_refused(tmp_path: Path) -> None:
    """They are one statement in two units, so the parser refuses both rather than letting one of them win."""
    with pytest.raises(SystemExit) as caught:
        _train(tmp_path, _dataset(tmp_path), budget=("--epochs", "2", "--steps", "6"))
    assert caught.value.code == 2
    assert not (tmp_path / "runs").exists()


def test_a_step_budget_that_is_not_positive_is_a_usage_error(tmp_path: Path, capsys) -> None:
    """``--steps 0`` is a budget that fits nothing, refused by name before any run directory is written."""
    assert _train(tmp_path, _dataset(tmp_path), budget=("--steps", "0")) == 3
    assert "--steps must be positive" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


# ---------------------------------------------------------------------------- the two checkpoints


def test_a_run_whose_best_epoch_is_its_last_writes_one_checkpoint(tmp_path: Path) -> None:
    """When the best epoch is the last one, the two checkpoints are one model and one file is written.

    `_dataset`'s mapping is learnable, so the run ends on its best epoch - and a second file holding the same weights
    would say nothing while costing another copy of the model. The summary names both either way.
    """
    assert _train(tmp_path, _dataset(tmp_path)) == 0
    run = _run_dir(tmp_path)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))

    assert summary["best_epoch"] == summary["epochs"], "this fixture has to end on its best epoch"
    assert summary["checkpoint"] == str(run / "policy.pt") and (run / "policy.pt").exists()
    assert summary["checkpoint_last"] is None and not (run / "policy_last.pt").exists()


def test_a_run_whose_best_epoch_is_not_its_last_writes_both_checkpoints(tmp_path: Path) -> None:
    """The second file: `policy_last.pt` holds the epoch the run stopped on, which is not the one it measured best.

    The trap dataset makes that case deterministic - one episode is fitted and one answers something else - and the two
    files are then two *different* models, both of them loadable checkpoints of the same run.
    """
    # The learning rate is the loop's trap fixture's: at the tool's default 1e-5 twenty epochs barely move the model,
    # and a validation loss that has not started rising has not separated the two epochs yet.
    assert (
        _train(
            tmp_path,
            _trapped(tmp_path),
            "--validation-fraction",
            "0.5",
            "--learning-rate",
            "1e-2",
            budget=("--epochs", "20"),
        )
        == 0
    )
    run = _run_dir(tmp_path)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))

    assert summary["best_epoch"] < summary["epochs"], "the fixture has to make the best epoch an early one"
    final = run / "policy_last.pt"
    assert final.exists() and summary["checkpoint_last"] == str(final)
    best = load_checkpoint(run / "policy.pt")
    last = load_checkpoint(final)
    assert last["identity"] == best["identity"], "both files are checkpoints of the same model and the same dataset"
    assert last["training"]["best_epoch"] == summary["best_epoch"], "the file is the same run's record"
    assert any(
        not torch.equal(value, last["weights"][name]) for name, value in best["weights"].items()
    ), "the last epoch's file holds the best epoch's weights, so the second file is a copy of the first"
    assert load_policy(final).chunk_size == 4, "and the evaluation stage can load it"


def test_it_refuses_an_observation_key_that_selects_no_column(tmp_path: Path) -> None:
    """The name is the study's independent variable, so a key that matches nothing is refused rather than trained on."""
    assert _train(tmp_path, _dataset(tmp_path), "--observation", "privileged") == 3


def test_it_refuses_a_dataset_whose_actions_are_offsets(tmp_path: Path) -> None:
    """A run steps absolute targets; a coded row is an offset from a reference, and the two are not interchangeable."""
    relative = _dataset(tmp_path, ActionRepresentation.RELATIVE)
    assert _train(tmp_path, relative) == 3


def test_it_refuses_a_run_of_no_epochs(tmp_path: Path) -> None:
    """Zero epochs would write a checkpoint of an untrained model under the name of a trained one."""
    assert _train(tmp_path, _dataset(tmp_path), "--epochs", "0") == 3


def test_the_groups_a_model_reads_are_the_groups_its_keys_name_and_not_one_per_key() -> None:
    """Several keys of one group are one group: the model's input is one row per group, and a term set is its columns.

    One entry per key made the group list four copies of ``policy`` for four term keys, and the model assembled its
    input by concatenating the same row four times - a model built for seventeen channels handed sixty-eight. The bug
    only appears with a term-level selection, which is exactly the selection this study is made of.
    """
    assert groups_of(("policy",)) == ("policy",)
    assert groups_of(("policy.joint_pos_rel", "policy.joint_vel_rel", "policy.side_command")) == ("policy",)
    assert groups_of(("privileged", "policy.joint_pos_rel")) == ("privileged", "policy"), "first seen, in order"
    assert groups_of(("policy.a", "privileged.b", "policy.c")) == ("policy", "privileged"), "not one per key, and not sorted"


def test_a_term_selected_model_trains_on_those_columns_and_records_one_group(tmp_path: Path) -> None:
    """The end of the same path: the checkpoint's group list is one group and its width is the columns selected."""
    assert (
        _train(
            tmp_path,
            _dataset(tmp_path),
            "--observation",
            "policy.joint_pos_rel",
            "--observation",
            "policy.joint_vel_rel",
            "--tag",
            "smoke",
        )
        == 0
    )
    run = _run_dir(tmp_path)
    identity = json.loads((run / "identity.json").read_text(encoding="utf-8"))
    model = json.loads((run / "model.json").read_text(encoding="utf-8"))
    assert identity["groups"] == ["policy"], "two keys of one group are one group"
    assert identity["observation_names"] == [
        "policy.joint_pos_rel.0",
        "policy.joint_pos_rel.1",
        "policy.joint_vel_rel.0",
        "policy.joint_vel_rel.1",
        "policy.joint_vel_rel.2",
    ]
    assert model["observation_dim"] == _OBSERVATION, "the five columns selected, not the group twice"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="there is no device generator to seed")
def test_the_seed_reaches_the_device_generator_too() -> None:
    """`--device cuda:0` is the default, and a dropout mask is drawn on that device.

    `torch.manual_seed` seeds the CPU generator **and every device's** — `torch.cuda.manual_seed_all` is what it calls
    — so `seed_everything` covers the device without a second call. Measured rather than assumed: a device generator
    that ignored the seed draws different numbers the second time.
    """
    seed_everything(7)
    first = torch.rand(4, device="cuda")
    seed_everything(7)
    assert torch.equal(first, torch.rand(4, device="cuda")), "the device RNG ignored the seed"


def test_the_seed_makes_every_global_generator_reproducible() -> None:
    """The measurement behind the claim: the same seed draws the same numbers, a different one draws others."""
    seed_everything(7)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    seed_everything(8)
    other = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    seed_everything(7)
    again = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert again == first, "the same seed did not reproduce the three draws"
    assert other != first, "a different seed drew the same numbers"
