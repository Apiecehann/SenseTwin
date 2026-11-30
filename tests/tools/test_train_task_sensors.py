"""What the model reads: the frames a LeRobot dataset carries, the cameras a model names, and the blocks reading them.

A run with no model file trains on state alone and says so; a file's `sensors` block names one or two of the views a
collection kept, and the encoder each is read through. The cases here are those, and the refusals of a sensor block
that names a camera the dataset holds no frames of or a block nothing builds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy import CAMERA_GROUP, CheckpointMismatch, load_policy

from _train_task_scene import (
    _FRAME_HEIGHT,
    _FRAME_WIDTH,
    _WRIST,
    _dataset,
    _framed,
    _framed_pair,
    _model_file,
    _run_dir,
    _train,
    _train_file,
)


def test_it_trains_on_the_frames_a_lerobot_dataset_holds(tmp_path: Path) -> None:
    """A model file's ``sensors.cameras``: the frames become a ResNet per camera, and the checkpoint records them.

    The whole three-stage pipeline's middle step, on the one format that carries pictures. What the run record has to
    say is which cameras the model reads — a *position* on its image axis, which no tensor shape can carry — so the
    identity holds them and `load_policy` refuses a run whose observation declares another list.
    """
    dataset = _framed(tmp_path)
    model = _model_file(tmp_path, _WRIST + "  backbone: resnet18\n")
    assert _train_file(tmp_path, dataset, model) == 0

    run = _run_dir(tmp_path)
    identity = json.loads((run / "identity.json").read_text(encoding="utf-8"))
    assert identity["cameras"] == ["wrist"], "the camera axis is part of what a checkpoint may be loaded onto"

    record = json.loads((run / "model.json").read_text(encoding="utf-8"))
    assert record["cameras"] == ["wrist"] and record["backbone"] == "resnet18"
    assert record["parameters"] > 10_000_000, "a visual ACT is a ResNet per camera, not the state-only model"

    samples = json.loads((run / "dataset.json").read_text(encoding="utf-8"))["samples"]
    assert samples["frames_of"]["cameras"] == ["wrist"]
    assert (samples["frames_of"]["height"], samples["frames_of"]["width"]) == (_FRAME_HEIGHT, _FRAME_WIDTH)

    policy = load_policy(run / "policy.pt", cameras=("wrist",))
    assert policy.cameras == ("wrist",)
    with pytest.raises(CheckpointMismatch, match="do not include"):
        load_policy(run / "policy.pt", cameras=())


def test_a_run_with_no_model_file_reads_no_camera_and_says_so(tmp_path: Path, capsys) -> None:
    """The sensor side has no flag, so a run that names no file trains on state alone — and the line says which views
    the dataset was holding while it did.

    The line is the difference between a statement and a silence: the frames are on disk, the model is not reading
    them, and a reader of the run has to be able to see that the omission was the configuration's and not the tool's.
    """
    assert _train(tmp_path, _framed(tmp_path), "--epochs", "1") == 0
    printed = capsys.readouterr().out
    assert "no camera read" in printed and "['wrist']" in printed, printed
    record = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert record["cameras"] == [] and record["parameters"] < 10_000_000, "a state-only ACT is small"


def test_it_trains_on_one_camera_of_a_two_camera_collection(tmp_path: Path) -> None:
    """``sensors.cameras`` names one view of a collection that kept several, and the model reads only that one.

    A dataset is the collection's, so it carries every view the collection's task observed; a model is trained on the
    views its own sheet *names*, and the two lists differing is the ordinary case rather than a mistake. The three facts
    that have to survive the run are separate: the dataset still holds both views, the checkpoint's identity carries the
    model's own axis (``['wrist']``), and the run record says which views were held beside the one that was read. What a
    later evaluation is checked against is then the collection's own observation surface - the two cameras - from which
    the model's list is a *selection*, which is what ``load_policy`` accepts and what the controller slices by name.
    """
    dataset = _framed_pair(tmp_path)
    assert _train_file(tmp_path, dataset, _model_file(tmp_path, _WRIST)) == 0

    run = _run_dir(tmp_path)
    identity = json.loads((run / "identity.json").read_text(encoding="utf-8"))
    assert identity["cameras"] == ["wrist"], "the identity is the model's own axis, not the dataset's views"

    written = json.loads((run / "dataset.json").read_text(encoding="utf-8"))
    assert written["samples"]["frames_of"]["cameras"] == ["wrist"], "the frames the batch holds are the wrist's"
    assert sorted(written["manifest"]["videos"]) == ["scene", "wrist"], "the dataset itself still holds both views"
    # Held in the *format's* order and not the collection's: a dataset's views are read out of its own manifest, and the
    # model names the one it reads - which is why a camera is selected by name rather than by position.
    assert sorted(json.loads((run / "run.json").read_text(encoding="utf-8"))["cameras_held"]) == ["scene", "wrist"]

    policy = load_policy(run / "policy.pt", cameras=("wrist", "scene"))
    assert policy.cameras == ("wrist",), "the run observes the collection's views; the model reads the one it names"
    assert policy.model.config.sensors.channels(CAMERA_GROUP) == 3
    assert len(policy.model.encoders) == 1, "one camera read is one encoder, not one per observed view"


def test_a_camera_the_dataset_holds_no_frames_of_is_refused_by_name(tmp_path: Path) -> None:
    """The HDF5 copy of the same collection is numbers only, and its refusal says where the frames are."""
    assert _train_file(tmp_path, _dataset(tmp_path), _model_file(tmp_path, _WRIST, name="wrist.yml")) == 3
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"
    # And a camera the recording never kept is refused against a dataset that does carry frames.
    scene = _model_file(tmp_path, _WRIST.replace("wrist", "scene"), name="scene.yml")
    assert _train_file(tmp_path, _framed(tmp_path), scene) == 3


def test_it_reads_a_camera_through_the_encoder_the_file_names(tmp_path: Path) -> None:
    """``sensors.encoders``: a block other than the default ResNet, per camera, all the way into the loaded policy.

    The encoder is an *architecture* decision, so it travels in the checkpoint's configuration: nothing about the
    evaluation stage has to be told which block a run was trained through, and the loaded model's own modules are the
    answer to "what read the frames". ``pretrained`` stays off: a test must not download weights to check a sheet, and
    what is being pinned is that the named block is the one that was built.
    """
    pytest.importorskip("timm")
    dataset = _framed(tmp_path)
    body = _WRIST + "  encoders:\n    - {source: wrist, name: timm, model: vit_tiny_patch16_224}\n"
    assert _train_file(tmp_path, dataset, _model_file(tmp_path, body)) == 0

    run = _run_dir(tmp_path)
    model = json.loads((run / "model.json").read_text(encoding="utf-8"))
    assert model["encoders"] == [
        {
            "source": "wrist",
            "group": "camera",
            "name": "timm",
            "model": "vit_tiny_patch16_224",
            "pretrained": False,
            "frozen": False,
            "in_chans": 3,
            "resize": True,
            "options": {},
        }
    ], "the block is one camera's, and the configuration says which"
    assert model["trainable_parameters"] == model["parameters"], "nothing was frozen, so everything is fitted"
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["encoders"] == [
        "wrist=timm:vit_tiny_patch16_224"
    ], "the run record says what read the frames, in the same words the log line does"

    from policy.encoders import TimmEncoder

    policy = load_policy(run / "policy.pt", cameras=("wrist",))
    assert isinstance(policy.model.encoders[0], TimmEncoder)
    assert policy.model.encoders[0].input_size == (224, 224), "the loaded block is the one that was trained"
    assert policy.model.encoders[0].channels == 3


def test_a_frozen_encoder_is_recorded_as_a_smaller_trainable_model(tmp_path: Path) -> None:
    """``frozen: true``: a pretrained body kept fixed, and the checkpoint says how much is actually fitted."""
    pytest.importorskip("timm")
    body = (
        _WRIST + "  encoders:\n    - {source: wrist, name: timm, model: vit_tiny_patch16_224, frozen: true}\n"
    )
    assert _train_file(tmp_path, _framed(tmp_path), _model_file(tmp_path, body)) == 0
    model = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert model["encoders"][0]["frozen"] is True
    assert model["trainable_parameters"] < model["parameters"] / 10, "a frozen ViT body is most of the model"
    assert model["trainable_parameters"] > 0, "the projection into the transformer is always trained"


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (_WRIST + "  encoders:\n    - {source: head, name: resnet}\n", "do not hold"),
        (_WRIST + "  backbone: resnet199\n", "unknown backbone"),
        (_WRIST + "  encoders:\n    - {source: wrist, name: nosuchblock, model: x}\n", "unknown encoder"),
        (_WRIST + "  encoders:\n    - {source: wrist, name: timm}\n", "is named by its model"),
    ],
)
def test_a_sensor_setting_that_names_nothing_is_refused(
    tmp_path: Path, capsys, body: str, fragment: str
) -> None:
    """Every one is a usage error before the run directory exists, and the message says what it was looking for.

    These are checked when the file is built rather than when it is read, because each names a *camera* or a block:
    which views carry frames is the dataset's answer, and which blocks exist is the encoder tier's. The refusal is the
    tool's own exit code either way, so a sweep's bad sheet costs a message rather than a half-written run directory.
    """
    assert _train_file(tmp_path, _framed(tmp_path), _model_file(tmp_path, body)) == 3
    assert fragment in capsys.readouterr().err, "the refusal names what it looked for"
    assert not (tmp_path / "runs").exists(), "a refused run writes nothing"


def test_a_model_file_states_the_cameras_the_model_reads(tmp_path: Path) -> None:
    """`sensors.cameras` is the model's own input axis, and the file is the only place it is stated."""
    model = _model_file(tmp_path, _WRIST)
    assert _train_file(tmp_path, _framed(tmp_path), model) == 0
    identity = json.loads((_run_dir(tmp_path) / "identity.json").read_text(encoding="utf-8"))
    assert identity["cameras"] == ["wrist"]
    record = json.loads((_run_dir(tmp_path) / "model.json").read_text(encoding="utf-8"))
    assert record["cameras"] == ["wrist"]
