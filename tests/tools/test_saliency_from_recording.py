"""A model's weights on the pixels of its own input, out of a recording and a checkpoint.

**Why this file exists.** ``tools/saliency_from_recording.py`` joins two things that were built to be joined but never
have been at test time: a recording, which holds the exact observation and the exact frames a model was handed, and a
checkpoint, whose path the recording itself names. Every way that join can be wrong produces a picture that looks like an
explanation — the wrong row, the wrong camera, the wrong columns of the observation, a frame on the wrong grid, a
darkening that is not the weight — so the tests below are about the join. The arithmetic of a weight is
``tests/policy/test_attribution.py``'s, measured there against a model whose answer is written down; no simulator is
built here either, because a recording is written by the recorder and read back.

**This file is the join; the display half is beside it.** ``figure``, ``darken`` and ``scale_weight`` and the
settings they refuse are `test_saliency_from_recording_picture.py`; the scene the two files share — the recording,
the checkpoint it names and the frames — is `_saliency_from_recording_scene.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from policy.checkpoint import load_policy  # noqa: E402
from policy.encoders import CAMERA_GROUP  # noqa: E402
from recording import RecordingError, read_recording  # noqa: E402
from runtime.diagnostics import PLAN_PREFIX  # noqa: E402

from tools.saliency_from_recording import (  # noqa: E402
    INDEX_FILE,
    PAGE_FILE,
    SALIENCY_SUBDIR,
    analyse,
    checkpoint_of,
    choose_trials,
    frames_row,
    main,
    observation_row,
)

from _saliency_from_recording_scene import (
    ACTION_NAMES,
    CHUNK,
    HEIGHT,
    OBSERVATION_NAMES,
    WIDTH,
    _built,
    _checkpoint,
    _event,
    _frame,
    _observation,
    _recording,
)


# ------------------------------------------------------------------ the join


def test_the_observation_is_read_out_of_the_recording_by_channel_name(tmp_path: Path) -> None:
    """The checkpoint names its columns; the recording names every column; the two are one vocabulary."""
    recording, checkpoint = _built(tmp_path, rows=3, closes=(_event(length=3),))
    read = read_recording(recording)
    model = load_policy(checkpoint, device="cpu", cameras=read.views)
    row = observation_row(read, model, row=1, env=0)
    assert set(row) == {"policy"}
    assert tuple(row["policy"].shape) == (1, len(OBSERVATION_NAMES))
    assert np.allclose(row["policy"][0].numpy(), _observation(1)[0])


def test_the_frames_are_the_recorded_bytes_as_floats_in_the_renderers_layout(tmp_path: Path) -> None:
    """What the model is handed is what the environment's camera group held: the same bytes over 255."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2),))
    read = read_recording(recording)
    frames, pixels = frames_row(read, ("wrist", "scene"), row=1, env=0)
    assert tuple(frames.shape) == (1, 2, HEIGHT, WIDTH, 3)
    assert np.array_equal(pixels[0], _frame(1)[0])
    assert np.allclose(frames[0, 0].numpy(), _frame(1)[0] / 255.0)


def test_the_checkpoint_is_the_one_the_recording_names(tmp_path: Path) -> None:
    """Read out of the file's own identity: a checkpoint the recording does not name is not this recording's."""
    recording, checkpoint = _built(tmp_path, rows=1, closes=(_event(length=1),))
    read = read_recording(recording)
    assert checkpoint_of(read) == checkpoint
    assert read.identity["checkpoint"] == str(checkpoint)


def test_a_recording_that_names_no_checkpoint_is_refused(tmp_path: Path) -> None:
    """A recording of a run that loaded no model has no weights to attribute to its frames."""
    recording = _recording(tmp_path, checkpoint=None, rows=1, closes=(_event(length=1),))
    read = read_recording(recording)
    with pytest.raises(RecordingError, match="does not name the checkpoint"):
        checkpoint_of(read)


def test_a_checkpoint_that_is_no_longer_there_is_refused_by_name(tmp_path: Path) -> None:
    """A moved checkpoint cannot be claimed to be the one that ran, and saying so is better than a traceback."""
    checkpoint = _checkpoint(tmp_path)
    checkpoint.unlink()
    recording = _recording(tmp_path, checkpoint=checkpoint, rows=1, closes=(_event(length=1),))
    with pytest.raises(RecordingError, match="no file there"):
        checkpoint_of(read_recording(recording))


def test_it_writes_a_picture_per_camera_an_index_and_a_page(tmp_path: Path) -> None:
    """The whole path: a recording and a checkpoint in, pictures, an index and a page out."""
    recording, checkpoint = _built(tmp_path, rows=4, closes=(_event(length=4),))
    index = analyse(recording, seeds=[21], device="cpu")

    out = tmp_path / SALIENCY_SUBDIR
    assert index["source"] == str(recording)
    assert index["checkpoint"] == str(checkpoint)
    assert index["run"] == "unit-saliency"
    assert index["plant"] == "high-pd"
    assert index["method"] == "gradient"
    assert index["views"] == ["wrist", "scene"]
    assert index["counts"] == {"frames": 2, "trials": 1, "success": 2, "failed": 0, "error": 0}
    assert (out / INDEX_FILE).exists() and (out / PAGE_FILE).exists()
    written = json.loads((out / INDEX_FILE).read_text(encoding="utf-8"))
    assert written == index
    for entry in index["frames"]:
        assert (out / entry["file"]).exists()
        assert entry["file"] == f"seed-000021-success-{entry['view']}-step0002.png"
        assert entry["seed"] == 21 and entry["trial"] == 0 and entry["env"] == 0
        assert entry["step"] == 2 and entry["step_in_trial"] == 2 and entry["steps_in_trial"] == 4
        assert entry["weight"]["max"] > 0.0
        assert 0.0 <= entry["weight"]["ignored_fraction"] <= 1.0
    page = (out / PAGE_FILE).read_text(encoding="utf-8")
    assert "seed 21 — success" in page
    assert INDEX_FILE in page or ".png" in page


def test_the_step_a_trial_is_attributed_at_is_the_one_the_flag_names(tmp_path: Path) -> None:
    """``--step`` is an absolute control step, and the rows spread evenly are ``--steps`` of them."""
    recording, _ = _built(tmp_path, rows=6, closes=(_event(length=6),))
    index = analyse(recording, seeds=[21], control_steps=[4], device="cpu")
    assert [entry["step"] for entry in index["frames"]] == [4, 4]
    assert [entry["step_in_trial"] for entry in index["frames"]] == [4, 4]
    spread = analyse(recording, seeds=[21], steps=3, out=tmp_path / "spread", device="cpu")
    assert sorted({entry["step_in_trial"] for entry in spread["frames"]}) == [1, 3, 5]


def test_a_step_that_belongs_to_another_trial_is_refused(tmp_path: Path) -> None:
    """A recording holds several trials per environment, and a step is attributed as part of the trial it is in."""
    recording, _ = _built(
        tmp_path,
        rows=6,
        at={2: (_event(length=2, seed=21),)},
        closes=(_event(length=4, index=2, seed=22),),
    )
    first = analyse(recording, seeds=[21], steps=1, out=tmp_path / "first", device="cpu")
    assert {entry["step"] for entry in first["frames"]} == {1}, "a two-row trial's middle is its second row"
    assert analyse(recording, seeds=[22], steps=1, out=tmp_path / "second", device="cpu")["counts"]["frames"] == 2
    with pytest.raises(RecordingError, match="is not in the trial"):
        analyse(recording, seeds=[21], control_steps=[5], out=tmp_path / "beyond", device="cpu")


def test_only_the_trials_whose_frames_were_kept_can_be_attributed(tmp_path: Path) -> None:
    """A recording that kept one world's frames has one world's pictures, and says which flag records them all."""
    recording, _ = _built(
        tmp_path, rows=2, frame_envs=1, env_index=0, closes=(_event(env=1, length=2),), cameras=("wrist", "scene")
    )
    read = read_recording(recording)
    with pytest.raises(RecordingError, match="--video-env all"):
        choose_trials(read)


def test_a_seed_that_is_not_a_trial_is_refused_and_the_ones_there_are_named(tmp_path: Path) -> None:
    """A seed is how a trial is asked for, so a seed the recording does not hold is a question with no answer."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2, seed=21),))
    with pytest.raises(RecordingError, match="seeded \\[99\\]"):
        analyse(recording, seeds=[99], device="cpu")


def test_a_state_only_checkpoint_has_no_pixels_to_attribute(tmp_path: Path) -> None:
    """A model that reads no camera is explained by its proprioception, not by a picture."""
    checkpoint = _checkpoint(tmp_path, cameras=())
    recording = _recording(tmp_path, checkpoint=checkpoint, rows=2, closes=(_event(length=2),))
    with pytest.raises(RecordingError, match="no camera"):
        analyse(recording, seeds=[21], device="cpu")


def test_a_channel_the_checkpoint_reads_but_the_recording_does_not_hold_is_refused(tmp_path: Path) -> None:
    """A row of the right width holding another column's numbers is a weight of the wrong pixels."""
    checkpoint = _checkpoint(tmp_path, names=(*OBSERVATION_NAMES, "policy.side_command"))
    recording = _recording(tmp_path, checkpoint=checkpoint, rows=2, closes=(_event(length=2),))
    with pytest.raises(RecordingError, match="does not hold it"):
        analyse(recording, seeds=[21], device="cpu")


def test_an_action_name_is_resolved_against_the_checkpoints_own_list(tmp_path: Path) -> None:
    """``--actions arm.gripper`` is the checkpoint's vocabulary, so the tool reads it from the checkpoint."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2),))
    index = analyse(recording, seeds=[21], actions=["arm.gripper"], device="cpu")
    assert index["target"]["actions"] == [len(ACTION_NAMES) - 1]
    by_index = analyse(recording, seeds=[21], actions=["0"], out=tmp_path / "indexed", device="cpu")
    assert by_index["target"]["actions"] == [0]
    with pytest.raises(RecordingError, match="answers no action"):
        analyse(recording, seeds=[21], actions=["arm.elbow"], out=tmp_path / "named", device="cpu")


def test_every_method_reaches_the_index_and_the_pictures(tmp_path: Path) -> None:
    """The method is the question, so the index says which one was asked and the file is written either way."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2),))
    for method in ("gradient", "gradient-input", "integrated-gradients", "occlusion", "attention"):
        out = tmp_path / method
        index = analyse(
            recording, seeds=[21], method=method, out=out, device="cpu", steps=1, patch=32, stride=32, ig_steps=2
        )
        assert index["method"] == method
        assert index["counts"]["frames"] == 2
        assert all((out / entry["file"]).exists() for entry in index["frames"])
        assert all(entry["weight"]["max"] > 0.0 for entry in index["frames"])


def test_the_plan_cursor_says_whether_the_model_was_asked_at_that_row(tmp_path: Path) -> None:
    """The rows the model read are the rows the cursor says it read, and ``--replan`` takes exactly those."""
    recording, _ = _built(
        tmp_path,
        rows=4,
        cursors=[0, 7, 0, 12],
        plans=np.zeros((4, CHUNK * len(ACTION_NAMES)), dtype=np.float32),
        closes=(_event(length=4),),
    )
    read = read_recording(recording)
    spread = analyse(recording, seeds=[21], steps=1, out=tmp_path / "one", device="cpu")
    assert [entry["cursor"] for entry in spread["frames"]] == [0, 0], "the middle of this trial is a replan row"
    replanned = analyse(recording, seeds=[21], replan=True, steps=2, out=tmp_path / "replan", device="cpu")
    assert sorted({entry["step"] for entry in replanned["frames"]}) == [0, 2]
    assert {entry["cursor"] for entry in replanned["frames"]} == {0}
    other = analyse(recording, seeds=[21], steps=1, control_steps=[1], out=tmp_path / "other", device="cpu")
    assert {entry["cursor"] for entry in other["frames"]} == {7}, "a row inside an open chunk says which row of it"
    assert read.channels[f"{PLAN_PREFIX}/cursor"].shape[0] == 4


def test_a_plan_the_model_reproduces_is_reported_as_no_difference(tmp_path: Path) -> None:
    """The check that says the pictures are of the model that ran: re-predict the chunk the run recorded.

    The frames are stored raw here, so the model's answer from the recording has to be the recorded chunk exactly, up to
    float32 arithmetic. On a recording whose frames are JPEG the two differ, and that difference is the tool's own
    measurement of what the codec cost the model's answer (`--diagnostics plan`).
    """
    placeholder, checkpoint = _built(
        tmp_path, rows=2, cursors=[0, 0], plans=np.zeros((2, CHUNK * len(ACTION_NAMES)), dtype=np.float32)
    )
    read = read_recording(placeholder)
    model = load_policy(checkpoint, device="cpu", cameras=read.views)
    observation = observation_row(read, model, row=0, env=0)
    frames, _ = frames_row(read, model.cameras, row=0, env=0)
    with torch.no_grad():
        answer = model(observation, sensed={CAMERA_GROUP: frames}).reshape(-1).numpy().astype(np.float32)
    plans = np.stack([answer, answer])
    recording = _recording(
        tmp_path / "second", checkpoint=checkpoint, rows=2, cursors=[0, 0], plans=plans,
        closes=(_event(length=2),),
    )
    index = analyse(recording, seeds=[21], replan=True, out=tmp_path / "sal", device="cpu")
    assert all(entry["plan_error"] is not None and entry["plan_error"] < 1e-5 for entry in index["frames"])


def test_the_command_line_reports_what_it_wrote_and_refuses_what_it_cannot(tmp_path: Path, capsys) -> None:
    """The tool's own two exits: zero with a summary, three with the reason, and never a traceback."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2),))
    assert main([str(recording), "--trial", "21", "--device", "cpu", "--no-page"]) == 0
    printed = capsys.readouterr().out
    assert "[saliency] 2 frame(s) of 1 trial(s) by gradient" in printed
    assert str(tmp_path / SALIENCY_SUBDIR / INDEX_FILE) in printed
    assert not (tmp_path / SALIENCY_SUBDIR / PAGE_FILE).exists(), "--no-page writes the index and not the page"

    assert main([str(recording), "--trial", "99", "--device", "cpu"]) == 3
    assert "no trial of" in capsys.readouterr().err
    assert main([str(recording), "--trial", "21", "--all-trials", "--device", "cpu"]) == 3
    assert "one command cannot answer both" in capsys.readouterr().err
    assert main([str(tmp_path / "nowhere"), "--device", "cpu"]) == 3
    assert "no recording" in capsys.readouterr().err


def test_the_page_carries_the_settings_that_made_the_pictures(tmp_path: Path) -> None:
    """A picture of a weight is only readable beside the method, the target and the scale that produced it."""
    recording, _ = _built(tmp_path, rows=2, closes=(_event(length=2),))
    index = analyse(
        recording, seeds=[21], method="occlusion", patch=32, stride=32, normalise="mean", floor=0.2, gamma=0.5,
        device="cpu", out=tmp_path / "page",
    )
    page = (tmp_path / "page" / PAGE_FILE).read_text(encoding="utf-8")
    assert "occlusion" in page and "mean" in page and "0.20" in page and "0.50" in page
    assert index["display"] == {"normalise": "mean", "percentile": 99.0, "gamma": 0.5, "floor": 0.2}
    assert index["patch"] == 32 and index["stride"] == 32
    assert Image.open(tmp_path / "page" / index["frames"][0]["file"]).size[0] == 3 * WIDTH + 2 * 6
