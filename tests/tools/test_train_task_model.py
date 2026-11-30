"""Which model is fitted, and how a run states it: the `--model` word, its flags, and a `--model-config` file.

`tests/tools/test_train_task.py` runs the tool end to end; the cases here are about the model a run builds - `dp`
against the default `act`, the denoiser and the attention heads that belong to one of the two networks, the four
variations a checkpoint tells apart by its own records, and the file that is the other spelling of the architecture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy import CAMERA_GROUP, load_policy
from tools.train_task import main

from _train_task_scene import (
    _DP_MODEL,
    _SPEC_HASH,
    _dataset,
    _framed,
    _model_file,
    _run_dir,
    _train,
    _train_dp,
    _train_file,
)


# ---------------------------------------------------------------------------- the other model


def test_it_trains_a_diffusion_policy_and_the_checkpoint_says_which_model_it_is(tmp_path: Path) -> None:
    """``--model dp``: the same stage, the same dataset and the same loop, one denoising model.

    What the run has to record is that the file holds a *diffusion policy*: the word in the checkpoint is what the
    evaluation stage dispatches on, so the run record, ``model.json`` and ``summary.json`` all say ``dp``, and the
    history's terms are the objective's own (``mse``) rather than ACT's. The loaded model is then a
    ``DiffusionPolicy`` whose configuration came out of the file - schedule, ladder and the seed its sampling starts
    from - with no framework told anything.
    """
    from policy import DiffusionPolicy

    samples = _dataset(tmp_path)
    assert _train_dp(tmp_path, samples, "--epochs", "1") == 0
    run = _run_dir(tmp_path)

    model = json.loads((run / "model.json").read_text(encoding="utf-8"))
    assert model["model"] == "dp"
    assert model["diffusion_steps"] == 8 and model["inference_steps"] == 8
    assert model["chunk_size"] == 4
    assert model["denoiser"]["name"] == "unet" and model["denoiser"]["width"] == 16
    assert model["denoiser"]["depth"] == 3 and model["denoiser"]["heads"] == 8, "the block's own shape is in the file"
    assert model["beta_schedule"] == "squaredcos"
    assert model["sensors"] == {"cameras": [], "backbone": "resnet18", "pretrained": False, "encoders": []}
    assert model["parameters"] > 0

    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "dp"
    assert set(summary["final_train_terms"]) == {"mse"}, "the objective is the noise's error, reported by its own name"
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["model"] == "dp"

    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert set(history["history"][0]["train_terms"]) == {"mse"}

    policy = load_policy(run / "policy.pt", spec_hash=_SPEC_HASH, groups=("policy",))
    assert isinstance(policy, DiffusionPolicy)
    assert policy.chunk_size == 4 and policy.inference_steps == 8
    assert policy.config.sample_seed == 0, "the run's seed travels in the file, so its evaluation is repeatable"
    assert policy.normalizer.action_range is not None, "a fitted normaliser carries the range the sampler bounds into"
    assert policy.cameras == ()


def test_a_setting_of_the_model_that_is_not_trained_is_refused_by_name(tmp_path: Path) -> None:
    """Two models' flags are two vocabularies, and stating the wrong one is a refusal rather than a silent default.

    ``_train`` states ACT's architecture; asking it for a diffusion policy is exactly the mistake this pins, and the
    reverse is the same mistake one flag over. Both are usage errors with nothing written, because a run that ignored
    ``--nheads`` (or ``--diffusion-steps``) would report numbers for a configuration nobody wrote down.
    """
    dataset = _dataset(tmp_path)
    assert _train(tmp_path, dataset, "--model", "dp") == 3
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"


def test_a_setting_of_the_other_model_is_refused_by_name(tmp_path: Path, capsys) -> None:
    """The refusal names the flag and the model it belongs to, and it happens before anything is read."""
    dataset = _dataset(tmp_path)
    assert _train(tmp_path, dataset, "--model", "dp") == 3
    message = capsys.readouterr().err
    assert "--nheads" in message and "ACT" in message and "never land" in message

    assert _train(tmp_path, dataset, "--diffusion-steps", "10") == 3
    message = capsys.readouterr().err
    assert "--diffusion-steps" in message and "Diffusion Policy" in message
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"


def test_a_chunk_the_denoiser_cannot_halve_is_refused_by_name(tmp_path: Path, capsys) -> None:
    """A horizon that does not halve into whole steps is a shape error in the middle of the U-Net's skips."""
    assert _train_dp(tmp_path, _dataset(tmp_path), "--chunk", "6") == 3
    assert "does not halve" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_chunk_a_transformer_denoiser_reads_without_halving_is_not_refused(tmp_path: Path) -> None:
    """The halving is the U-Net's rule and not the model's: a transformer over the horizon reads any length.

    The same horizon that the convolutional denoiser refuses by name, on the same dataset, trains once the run names the
    block that reads it — which is what "a rule that relates two fields belongs to the block they belong to" is for.
    """
    assert (
        _train_dp(
            tmp_path,
            _dataset(tmp_path),
            "--denoiser",
            "vit",
            "--nheads",
            "4",
            "--chunk",
            "6",
            "--epochs",
            "1",
        )
        == 0
    )
    model = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert model["chunk_size"] == 6 and model["denoiser"]["name"] == "vit"


def test_attention_heads_are_read_by_a_transformer_denoiser_and_refused_by_a_convolution(tmp_path: Path, capsys) -> None:
    """``--nheads`` is the one flag two networks read, and which run may state it is the denoiser's business.

    ACT's transformer reads attention heads and so does a transformer denoiser, but a convolutional denoiser has no head
    to give them to, so ``--model dp --nheads 4`` is refused by name. Both halves are asserted: the refusal, and that
    naming the transformer makes the same flag a setting that lands — otherwise the exception would quietly become "dp
    ignores ``--nheads``", which is the failure the refusal exists to prevent.
    """
    dataset = _dataset(tmp_path)
    assert _train_dp(tmp_path, dataset, "--nheads", "4") == 3
    message = capsys.readouterr().err
    assert "--nheads" in message and "ACT" in message and "never land" in message
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"
    assert _train_dp(tmp_path, dataset, "--denoiser", "vit", "--nheads", "4", "--epochs", "1") == 0
    model = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert model["denoiser"]["name"] == "vit" and model["denoiser"]["heads"] == 4


def test_both_axes_of_the_variation_travel_in_one_checkpoint(tmp_path: Path) -> None:
    """A transformer denoiser and a camera read through timm's ViT, in one run, and the file says which of the four.

    "unet and vit" names two decisions — how the horizon is mixed, and what reads a camera's frames — and each is a name
    in the run's configuration. What has to survive is both: the model word stays ``dp`` (the architecture), while
    ``denoiser.name`` and the encoder entry say which *variation* of it the weights belong to, so two ``dp`` files are
    told apart by their own records rather than by their names.
    """
    pytest.importorskip("timm")
    from policy import DiffusionPolicy

    dataset = _framed(tmp_path)
    model = _model_file(
        tmp_path,
        "sensors:\n  cameras: [wrist]\n  encoders:\n    - {source: wrist, name: timm, model: vit_tiny_patch16_224}\n",
        model=_DP_MODEL,
    )
    assert _train_file(tmp_path, dataset, model) == 0
    run = _run_dir(tmp_path)
    model_record = json.loads((run / "model.json").read_text(encoding="utf-8"))
    assert model_record["denoiser"]["name"] == "vit" and model_record["denoiser"]["heads"] == 4
    assert model_record["sensors"]["encoders"] == [
        {
            "source": "wrist",
            "group": CAMERA_GROUP,
            "name": "timm",
            "model": "vit_tiny_patch16_224",
            "pretrained": False,
            "frozen": False,
            "in_chans": 3,
            "resize": True,
            "options": {},
        }
    ], "the encoder entry is the camera group's, and it is in the file"
    assert model_record["sensors"]["cameras"] == ["wrist"]

    policy = load_policy(run / "policy.pt", cameras=("wrist",))
    assert isinstance(policy, DiffusionPolicy), "one architecture, two variations of it"
    assert policy.config.denoiser.name == "vit" and policy.config.denoiser.heads == 4
    assert policy.model.denoiser.width == model_record["denoiser"]["width"]
    assert policy.cameras == ("wrist",)


def test_it_trains_the_model_a_file_describes(tmp_path: Path) -> None:
    """`--model-config` is the other spelling of the architecture, and the run records which sheet it read."""
    model = _model_file(tmp_path, "pre_norm: true\n")
    assert _train_file(tmp_path, _dataset(tmp_path), model) == 0
    record = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert record["model"] == "act" and record["model_config"] == str(model)
    assert record["hidden_dim"] == 8 and record["pre_norm"] is True
    assert record["chunk_size"] == 4, "the file's horizon, and not a flag's"


def test_a_model_file_and_a_model_flag_are_refused_rather_than_ordered(tmp_path: Path, capsys) -> None:
    """One statement of one thing: the file names the model, so a flag that names it too is a usage error."""
    assert _train(tmp_path, _dataset(tmp_path), "--model-config", str(_model_file(tmp_path))) == 3
    err = capsys.readouterr().err
    assert "--model-config" in err and "--hidden-dim" in err
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"


def test_a_model_file_that_cannot_be_read_is_a_usage_error(tmp_path: Path, capsys) -> None:
    """A file that names no model, or a model nothing builds, costs a message rather than a run directory."""
    assert main(["--dataset", str(_dataset(tmp_path)), "--model-config", str(tmp_path / "absent.yml")]) == 3
    assert "cannot be read" in capsys.readouterr().err
    empty = tmp_path / "empty.yml"
    empty.write_text("chunk_size: 4\n", encoding="utf-8")
    assert main(["--dataset", str(_dataset(tmp_path)), "--model-config", str(empty)]) == 3
    assert "does not name its model" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()
