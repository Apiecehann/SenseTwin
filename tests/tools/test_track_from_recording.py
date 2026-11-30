"""A recording into a trial's tool path: the pictures, the numbers, and the refusals.

No simulator, no GPU and no camera tier: a recording is built here out of `recording.RunRecorder` with four tool poses
on a short line, and the whole path — read the poses, turn the quaternions into rotations, place the mounts, project,
write the files — runs on numpy and Pillow. Two claims are worth this file: that a picture is of *that row's* state and
not of its neighbour's, and that a recording which cannot produce a path is refused by a message that says what to ask a
run for instead (`docs/07-visualization` §12, §13).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")
pytest.importorskip("imageio")

from export.episode import ArmSpec, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from hardware.sensors.lens import LensModel  # noqa: E402
from recording import ENCODING_RAW, RunRecorder  # noqa: E402
from recording.schema import EpisodeEvent  # noqa: E402
from tools.track_from_recording import (  # noqa: E402
    MANIFEST_FILE,
    TRACK_SUBDIR,
    main,
    mounts_for,
    placed_camera,
    placement_of,
    trial_track,
)
from visualization.track import PATH_END_RGB, PATH_START_RGB  # noqa: E402

HEIGHT, WIDTH = 48, 64
"""A frame big enough to hold the plan-view inset the tool pastes into a still. The real mounts are 270x480, and a frame
of six by eight pixels was this test's first size — it is a recording, so the small size proves the path, and it is too
small to prove the *inset*, which the tool then skips (`visualization.track.MIN_INSET_SIDE`)."""

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet: where a real run's two mounts are stated, and what this fixture's camera statements are built from.

A recording carries no camera of its own, so `tools/track_from_recording.py` rebuilds one from the statement the *run*
wrote into its task spec (`spec.metadata.camera_mounts`, `tasks.spec.stated_mount`). A fabricated recording therefore has
to carry that statement or there is nothing to project a path into — which is the refusal the fixture's `spec` exists to
stay on the right side of, and the same statement a real run's frames were drawn with.
"""


def _camera_statements(views: tuple[str, ...]) -> dict:
    """Returns one stated mount per view, exactly as a run writes them into its recording's task spec."""
    from tasks.config_file import load_task_config
    from tasks.spec import stated_mount

    sensors = load_task_config(SHEET).sensors
    return {view: stated_mount(sensors, view) for view in views}

ENVS = 1
FPS = 30.0

STEP_M = np.array([0.01, 0.004, -0.01])
"""How far the tool moves per control step [m]. The line is short and mostly along the world's ``-z``, which is what a
grasp looks like from the side, and it is long enough to move several pixels at these lenses."""

START_M = np.array([0.5, 0.0, 0.1])
"""Where the trial's tool point starts [m]. Inside the tier's scene mount's view, which is what the stills need."""

WRIST_LENS = "fisheye_equidistant"
"""A wide wrist lens on purpose: the wrist mount sits 8.4 mm in front of the tool point, so a pinhole cannot see the
trail behind it and a 120-degree fisheye can. That is the geometry a still of a wrist camera runs into, not a choice."""


def _robot(ee_body: str = "panda_hand") -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("j0", "j1"),
                gripper_joint_names=("f0",),
                gripper_command_names=("g",),
                ee_body=ee_body,
            ),
        ),
    )


def _step(step: int, envs: int = ENVS) -> BatchStep:
    """One control step: the tool walking its line, with an identity rotation so the pose is easy to read.

    The commanded side is written too, and one step ahead, because `record_ee=True` declares **two** pose channels
    (`docs/11-recording` §2) and a step that carries only the measured one is refused.
    """
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    measured = np.concatenate([START_M + STEP_M * step, identity])
    commanded = np.concatenate([START_M + STEP_M * (step + 1), identity])
    return BatchStep(
        env_ids=np.arange(envs, dtype=np.int64),
        joint_position=np.full((envs, 2), float(step), dtype=np.float32),
        gripper_position=np.full((envs, 1), float(step), dtype=np.float32),
        action_joint=np.full((envs, 2), float(step) + 0.5, dtype=np.float32),
        action_gripper=np.full((envs, 1), 0.5, dtype=np.float32),
        ee_state=np.tile(measured, (envs, 1)).reshape(envs, 1, 7).astype(np.float32),
        ee_action=np.tile(commanded, (envs, 1)).reshape(envs, 1, 7).astype(np.float32),
    )


def _frame(step: int, offset: int = 0, size: tuple[int, int] = (HEIGHT, WIDTH)) -> np.ndarray:
    """One environment's frame: a ramp that moves with the step, so two frames cannot be confused."""
    height, width = size
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = (np.arange(height)[:, None] * 9 + step * 3) % 256
    frame[..., 1] = (np.arange(width)[None, :] * 7 + offset) % 256
    frame[..., 2] = 10 + step * 5
    return frame


def _lens(mode: str, fov: float, size: tuple[int, int] = (HEIGHT, WIDTH)) -> dict:
    height, width = size
    return LensModel.from_fov(mode, fov, width=width, height=height).to_dict()


def _recording(
    root: Path,
    *,
    rows: int = 4,
    views: tuple[str, ...] = ("wrist", "scene"),
    record_ee: bool = True,
    ee_body: str = "panda_hand",
    seed: int | None = 1000,
    wrist_lens: tuple[str, float] = (WRIST_LENS, 120.0),
    envs: int = ENVS,
    episodes: int = 1,
    size: tuple[int, int] = (HEIGHT, WIDTH),
    origins: list[list[float]] | None = None,
) -> Path:
    """Writes a small recording of one trial per world and returns its path."""
    lenses = {
        "wrist": _lens(*wrist_lens, size=size),
        "scene": _lens("perspective", 60.0, size=size),
    }
    identity: dict = {
        "run_id": "unit",
        "mode": "collect",
        # What a run's own identity carries, and what every reader of a recording rebuilds a camera from: the task
        # spec's per-view mount statement. Read off the shipped sheet so the fixture's cameras are the measured ones.
        "spec": {"metadata": {"camera_mounts": _camera_statements(views)}},
    }
    if origins is not None:
        identity["env_origins"] = [list(origin) for origin in origins]
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(ee_body),
        fps=FPS,
        num_envs=envs,
        task="unit",
        cameras={view: ("rgb",) for view in views},
        lenses={view: lenses[view] for view in views},
        record_ee=record_ee,
        env_index=0,
        frame_envs=envs,
        identity=identity,
        frame_encoding=ENCODING_RAW,
    )
    for episode in range(episodes):
        for step in range(episode * rows, (episode + 1) * rows):
            recorder.log_row(_step(step, envs))
            recorder.log_cameras(
                {view: np.stack([_frame(step, 0, size) for _ in range(envs)]) for view in views}
            )
        recorder.log_episodes(
            [
                EpisodeEvent(
                    env_id=world,
                    index=episode * envs + world + 1,
                    length=rows,
                    success=True,
                    extra={
                        "terminated": False,
                        "trial": episode * envs + world,
                        **({} if seed is None else {"seed": seed + episode * envs + world}),
                    },
                )
                for world in range(envs)
            ]
        )
    recorder.close()
    return root / "recording.rrd"


def _manifest(root: Path) -> dict:
    return json.loads((root / TRACK_SUBDIR / MANIFEST_FILE).read_text(encoding="utf-8"))


def test_a_recording_becomes_a_plan_a_perspective_and_stills(tmp_path: Path) -> None:
    """The whole picture set, and the numbers beside it, from four poses and two views."""
    _recording(tmp_path)
    assert main([str(tmp_path)]) == 0

    out = tmp_path / TRACK_SUBDIR
    manifest = _manifest(tmp_path)
    entry = manifest["trials"][0]
    assert entry["stem"] == "seed-001000-success"
    assert manifest["environment"] == 0 and manifest["arm"] == 0
    assert manifest["views"] == ["wrist", "scene"]
    assert manifest["lenses"] == {"wrist": "the recording's", "scene": "the recording's"}

    numbers = entry["path"]
    assert numbers["points"] == 4
    assert numbers["length_m"] == pytest.approx(3.0 * float(np.linalg.norm(STEP_M)))
    assert numbers["start_m"] == pytest.approx(START_M.tolist())
    assert numbers["end_m"] == pytest.approx((START_M + 3.0 * STEP_M).tolist())
    assert numbers["duration_s"] == pytest.approx(3.0 / FPS)

    # Every picture the manifest names is a file that exists, and the world views drew every segment of the path.
    for item in entry["files"].values():
        assert (out / item["file"]).exists(), f"{item['file']} was named and not written"
    assert entry["files"]["plan"]["segments"] == 3
    assert entry["files"]["perspective"]["segments"] == 3
    assert entry["files"]["plan"]["lens"].startswith("orthographic")
    assert (out / "seed-001000-success-plan.png").exists()
    assert (out / "seed-001000-success-step000003-scene.png").exists()
    assert (out / "seed-001000-success-step000003-stills.png").exists(), "a two-view still is one picture and not two"

    # The still is the recorded frame enlarged, with a plan-view inset in its corner: the two things that make a track
    # visible on a photograph of a light table (`docs/07-visualization` §13).
    assert entry["files"]["scene@3"]["panel"] == [WIDTH * 2, HEIGHT * 2]
    assert entry["files"]["scene@3"]["inset"] is True
    assert manifest["scale"] == 2 and manifest["inset"] == {"scale": 0.35}


def test_the_trail_grows_and_a_still_is_of_the_row_it_names(tmp_path: Path) -> None:
    """The claim worth the projection: the last still carries the whole trail, and the first carries one point."""
    _recording(tmp_path)
    assert main([str(tmp_path), "--steps", "4"]) == 0
    entry = _manifest(tmp_path)["trials"][0]

    # One still per row, and the trail on each is the part of the path that had happened by then: 0, 1, 2 and then 3
    # segments on the scene view, whose mount sees the whole line.
    assert entry["steps"] == [0, 1, 2, 3]
    assert entry["files"]["scene@0"]["segments"] == 0
    assert entry["files"]["scene@1"]["segments"] == 1
    assert entry["files"]["scene@3"]["segments"] == 3
    assert entry["files"]["wrist@3"]["segments"] > 0, "a 120-degree wrist lens sees the trail behind it"
    assert entry["files"]["wrist@0"]["trail_points"] == 1
    assert (tmp_path / TRACK_SUBDIR / entry["files"]["scene@3"]["file"]).exists()

    # And the path is drawn where the lens puts it: the last point's own pixel carries the ramp's end colour.
    from PIL import Image

    from recording import read_recording

    recording = read_recording(tmp_path / "recording.rrd")
    mounts = mounts_for(recording, ["scene"])
    event = recording.episodes_of(0)[0]
    path, rotations = trial_track(recording, event, env=0)
    row = recording.row_of(3)
    camera = placed_camera(
        mounts["scene"],
        placement=placement_of(mounts["scene"], ee_body="panda_hand"),
        position=path.positions[3],
        rotation=rotations[3],
        scale=2,
    )
    pixels, _, _ = camera.project(path.positions[3:])
    painted = np.asarray(Image.open(tmp_path / TRACK_SUBDIR / entry["files"]["scene@3"]["file"]).convert("RGB"))
    here = painted[int(round(pixels[0][1])), int(round(pixels[0][0]))]
    assert tuple(int(value) for value in here) == PATH_END_RGB, (
        "the last tool point is not the ramp's end colour at the pixel the mount projects it to"
    )
    single = np.asarray(
        Image.open(tmp_path / TRACK_SUBDIR / entry["files"]["wrist@0"]["file"]).convert("RGB")
    )
    assert not np.array_equal(single, np.zeros_like(single)), "the frame itself is still there"


def test_the_video_is_every_row_and_the_stills_are_the_sampled_ones(tmp_path: Path) -> None:
    """A video is one painted frame per recorded row; the stills are the rows `--steps` names and not the rest."""
    _recording(tmp_path)
    assert main([str(tmp_path), "--video", "--steps", "2"]) == 0
    entry = _manifest(tmp_path)["trials"][0]

    import imageio.v2 as imageio

    frames = imageio.mimread(str(tmp_path / TRACK_SUBDIR / "seed-001000-success-scene.mp4"))
    assert len(frames) == 4
    assert entry["files"]["scene.mp4"]["frames"] == 4
    assert entry["files"]["scene.mp4"]["segments"] == 6, "S segments over four growing trails: 0 + 1 + 2 + 3"
    assert len(entry["steps"]) == 2, "the stills are still the sampled rows"
    assert not (tmp_path / TRACK_SUBDIR / "seed-001000-success-step000001-scene.png").exists()


def test_one_trial_of_several_is_named_by_its_seed(tmp_path: Path) -> None:
    """`--list` says what a recording holds, and `--seed` draws one of them rather than the first."""
    path = _recording(tmp_path)
    assert main([str(path), "--list"]) == 0
    assert main([str(tmp_path), "--seed", "1000", "--steps", "1"]) == 0
    assert (tmp_path / TRACK_SUBDIR / "seed-001000-success-plan.png").exists()


def test_all_draws_every_worlds_trial_and_not_the_first_worlds(tmp_path: Path) -> None:
    """A trial is a world's episode, so a collection of four worlds is four trials and not one."""
    _recording(tmp_path, envs=3, rows=3)
    assert main([str(tmp_path), "--all", "--steps", "1", "--video", "--no-stills"]) == 0

    manifest = _manifest(tmp_path)
    assert [entry["env"] for entry in manifest["trials"]] == [0, 1, 2]
    assert [entry["stem"] for entry in manifest["trials"]] == [
        "seed-001000-success",
        "seed-001001-success",
        "seed-001002-success",
    ]
    assert manifest["environment"] is None, "there is no single environment a whole recording's trials ran in"
    assert manifest["environments"] == [0, 1, 2]
    out = tmp_path / TRACK_SUBDIR
    for seed in (1000, 1001, 1002):
        assert (out / f"seed-{seed:06d}-success-plan.png").exists()
        assert (out / f"seed-{seed:06d}-success-scene.mp4").exists()
    assert not (out / "seed-001001-success-step000002-stills.png").exists(), "--no-stills writes no grid"

    # `--seed` still picks exactly one of them, out of any world.
    assert main([str(tmp_path), "--seed", "1002", "--steps", "1", "--no-video"]) == 0
    assert _manifest(tmp_path)["environments"] == [2]


def test_a_frame_too_small_for_an_inset_is_still_written(tmp_path: Path) -> None:
    """An inset that cannot fit is a picture without an inset, and not a run that writes nothing.

    Six by eight pixels is under `visualization.track.MIN_INSET_SIDE` plus its border, and a tool that refused here would
    turn a cosmetic limit into a run with no output at all.
    """
    _recording(tmp_path, rows=2, size=(6, 8))
    assert main([str(tmp_path), "--step", "1", "--scale", "1"]) == 0
    entry = _manifest(tmp_path)["trials"][0]
    assert entry["files"]["scene@1"]["panel"] == [8, 6]
    assert entry["files"]["scene@1"]["inset"] is False
    assert (tmp_path / TRACK_SUBDIR / entry["files"]["scene@1"]["file"]).exists()


def test_a_world_fixed_camera_is_placed_by_the_environments_own_origin(tmp_path: Path) -> None:
    """A `parent is None` mount's prim is a child of the *environment*, so its world position carries that origin.

    Without the origins the tool places the scene camera as if the environment's frame were the world's, which is right
    for a one-environment run and a picture of the wrong place for any other: measured on a four-environment collect at
    2.5 m spacing, the trail fell 700 px below a 540-px frame. The wrist camera is unaffected either way, which is what
    makes this a test of the *world-fixed* rule rather than of placing a mount at all.
    """
    shifted, plain = tmp_path / "shifted", tmp_path / "plain"
    corners = [[1.25, -1.25, 0.0], [-1.25, 1.25, 0.0]]
    _recording(shifted, envs=2, rows=3, origins=corners)
    _recording(plain, envs=2, rows=3)
    for root in (shifted, plain):
        assert main([str(root), "--all", "--step", "2", "--no-video"]) == 0

    from PIL import Image

    def still(root: Path, name: str) -> np.ndarray:
        return np.asarray(Image.open(root / TRACK_SUBDIR / f"seed-001000-success-step000002-{name}.png"))

    assert not np.array_equal(still(shifted, "scene"), still(plain, "scene")), (
        "the environment's origin did not move the world-fixed camera"
    )
    assert np.array_equal(still(shifted, "wrist"), still(plain, "wrist")), (
        "the origin moved a camera that hangs off the hand, and it must not: a body-mounted mount is already placed in "
        "world coordinates by the recorded pose"
    )
    assert _manifest(shifted)["env_origins"] == corners
    assert _manifest(plain)["env_origins"] is None
    assert "states no environment origins" in (_manifest(plain)["note"] or ""), (
        "a recording that does not say where its worlds are has to say that its stills are shifted"
    )
    assert _manifest(shifted)["note"] is None, "a recording that states them has nothing to warn about"


def test_a_recording_that_never_asked_for_tool_poses_is_refused_by_name(tmp_path: Path, capsys) -> None:
    """The one input this tool cannot invent: the poses exist only when a run's export asked for them."""
    _recording(tmp_path, record_ee=False)
    assert main([str(tmp_path)]) == 3
    printed = capsys.readouterr().err
    assert "--export-space ee" in printed, "the refusal does not say what a run has to ask for"
    assert not (tmp_path / TRACK_SUBDIR / MANIFEST_FILE).exists()


def test_a_mount_on_a_body_the_recording_does_not_hold_is_refused(tmp_path: Path, capsys) -> None:
    """A camera placed by a guess draws a plausible picture of the wrong place, so it is a refusal and not a default."""
    _recording(tmp_path, ee_body="panda_other")
    assert main([str(tmp_path)]) == 3
    assert "panda_other" in capsys.readouterr().err


def test_a_view_or_a_seed_or_a_step_that_is_not_there_is_refused(tmp_path: Path, capsys) -> None:
    """Three ways to ask for something the recording does not hold, and each says which thing is missing."""
    _recording(tmp_path)
    assert main([str(tmp_path), "--views", "head"]) == 3
    assert "head" in capsys.readouterr().err
    assert main([str(tmp_path), "--seed", "999"]) == 3
    assert "999" in capsys.readouterr().err
    assert main([str(tmp_path), "--step", "900"]) == 3
    assert "900" in capsys.readouterr().err
    assert main([str(tmp_path), "--env", "7"]) == 3
    assert "environment" in capsys.readouterr().err


def test_the_tool_writes_where_it_is_told_and_reports_what_it_wrote(tmp_path: Path, capsys) -> None:
    """`--out` is the whole of where a picture lands, and the run prints the numbers it drew."""
    _recording(tmp_path)
    elsewhere = tmp_path / "pictures"
    assert main([str(tmp_path), "--out", str(elsewhere), "--steps", "1"]) == 0
    assert (elsewhere / "seed-001000-success-plan.png").exists()
    assert not (tmp_path / TRACK_SUBDIR).exists(), "the default directory was written as well as the one asked for"
    printed = capsys.readouterr().out
    assert "seed-001000-success" in printed and "point(s)" in printed


def test_a_recording_with_no_frames_draws_the_world_views_only(tmp_path: Path, capsys) -> None:
    """A state-only run still has a path: the poses are the file's, and the frames are a separate channel."""
    _recording(tmp_path, views=())
    assert main([str(tmp_path)]) == 0
    entry = _manifest(tmp_path)["trials"][0]
    assert set(entry["files"]) == {"plan", "perspective"}
    assert "only the world views" in capsys.readouterr().out


def test_the_tiers_own_wrist_camera_looks_away_from_the_tool_point_it_is_bolted_to(tmp_path: Path, capsys) -> None:
    """The wrist mount's optical centre is 8.4 mm *in front of* the tool point, so its own trail starts behind it.

    `examples/configs/move-cup.yml` states the mount 50 mm behind the finger midpoint — which sits at 0.0584 m, so the
    lens is at 0.0584 - 0.050 = 0.0084 m — along the hand's `+z` from the tool point, and looks along `+z` from there. A
    trail is the tool point, so at the row that point *is* the camera's own row the depth is negative and the tier's
    pinhole has no pixel for it — which is why a still of a wrist camera is mostly the frame and only a wide lens shows
    the trail (`docs/07-visualization` §13).
    """
    _recording(tmp_path, wrist_lens=("perspective", 73.74))
    assert main([str(tmp_path), "--steps", "1", "--step", "0", "--no-video"]) == 0
    entry = _manifest(tmp_path)["trials"][0]
    assert entry["files"]["wrist@0"]["trail_points"] == 1

    from recording import read_recording

    recording = read_recording(tmp_path / "recording.rrd")
    event = recording.episodes_of(0)[0]
    path, rotations = trial_track(recording, event, env=0)
    mount = mounts_for(recording, ["wrist"])["wrist"]
    assert placement_of(mount, ee_body="panda_hand") == "ee"
    camera = placed_camera(mount, placement="ee", position=path.positions[0], rotation=rotations[0])
    _, depths, inside = camera.project(path.positions[0:1])
    assert float(np.linalg.norm(np.asarray(camera.eye) - path.positions[0])) == pytest.approx(0.0084)
    assert float(depths[0]) < 0.0, "the tool point is in front of the lens and the mount looks the same way"
    assert not bool(inside[0]), "a pinhole has no pixel behind itself"


def test_a_whole_trial_on_every_frame_is_the_other_picture(tmp_path: Path) -> None:
    """`--whole-trial` is where it was going to go; the default is where it had been by then."""
    _recording(tmp_path)
    assert main([str(tmp_path), "--step", "1"]) == 0
    trail = _manifest(tmp_path)["trials"][0]["files"]["scene@1"]["segments"]
    assert main([str(tmp_path), "--step", "1", "--whole-trial"]) == 0
    whole = _manifest(tmp_path)["trials"][0]["files"]["scene@1"]["segments"]
    assert trail == 1 and whole == 3, "the trail at row 1 is one segment and the whole path is three"
