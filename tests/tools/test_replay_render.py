"""The replay tool: what it refuses, and what it copies from the recording it replays.

Everything here runs without a scene, which is the point of the tool being built out of a *reader* and a *recorder*: the
refusals are answerable from the arguments and the file, and the row it writes is a copy of a row it read. What needs a
live renderer — that a written pose reaches the tracer and that a variant draws one — is
``tests/integration/test_pose_replay.py`` and the appearance tests beside it. The one renderer *call* a frame draw makes
is stated here anyway, because a stand-in holds its order without a scene. This test verifies the call order;
actual RTX frame changes require a separate renderer integration check.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rerun")

import tools.replay_render_scene as replay_render_scene  # noqa: E402
from export.episode import ArmSpec, ObservationBlock, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from recording.recorder import RunRecorder  # noqa: E402
from recording.schema import (  # noqa: E402
    ACTION_GRIPPER,
    ACTION_JOINT,
    STATE_GRIPPER,
    STATE_JOINT,
    EpisodeEvent,
    RecordingError,
    observation_path,
    scene_path,
)
from tools.replay_render import (  # noqa: E402
    EXIT_USAGE,
    _episode_record,
    _snapshot,
    frame_worlds,
    main,
    observation_blocks_of,
    parse_args,
    pose_bodies,
    variant_tag,
)

ENVS = 2
JOINTS = 3
FINGERS = 2
BLOCKS = (
    ObservationBlock(name="policy.joint_pos_rel", channels=("arm.j1", "arm.j2")),
    ObservationBlock(name="policy.side_command", channels=("arm.side",)),
)
BODIES = ("robot", "table", "Cup_red")


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=tuple(f"arm_j{i}" for i in range(JOINTS)),
                gripper_joint_names=tuple(f"arm.f{i}" for i in range(FINGERS)),
                gripper_command_names=("gripper",),
                ee_body="arm.hand",
            ),
        ),
    )


def _step(row: int, envs: int = ENVS) -> BatchStep:
    """One row whose every channel says which row and environment it came from."""
    return BatchStep(
        env_ids=np.arange(envs, dtype=np.int64),
        joint_position=np.arange(envs * JOINTS, dtype=np.float64).reshape(envs, JOINTS) + row,
        gripper_position=np.full((envs, FINGERS), row + 0.5, dtype=np.float64),
        action_joint=np.arange(envs * JOINTS, dtype=np.float64).reshape(envs, JOINTS) - row,
        action_gripper=np.full((envs, 1), row + 0.25, dtype=np.float64),
        observation=np.concatenate(
            [
                np.full((envs, 2), row + 1.0, dtype=np.float32),
                np.full((envs, 1), row + 2.0, dtype=np.float32),
            ],
            axis=-1,
        ),
        observation_blocks=BLOCKS,
        scene_pose={body: np.full((envs, 7), row + 10.0 * index, dtype=np.float32) for index, body in enumerate(BODIES)},
    )


def _recording(tmp_path, *, rows: int = 3, bodies=BODIES, cameras=None, declared=None):
    """Writes a recording with poses and an observation, and returns it read back.

    `declared` is the camera half a run *stated* rather than the frames it kept, which is what a state-only collection
    records in its identity (``docs/02-tasks`` §12): a recording with no frames but a declaration is the one a second
    pass exists to draw, and one with neither is the run that has nothing to draw at all.
    """
    from recording.reader import read_recording

    identity = {"run_id": "unit-source", "spec_hash": "abc123"}
    if declared is not None:
        identity["cameras"] = {
            "declared_views": list(declared),
            "declared_observe": [],
            "built": False,
            "state_only": True,
        }
    recorder = RunRecorder(
        tmp_path / "source.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        observation_blocks=BLOCKS,
        cameras=cameras or {},
        scene_bodies=bodies,
        identity=identity,
    )
    for row in range(rows):
        recorder.log_row(_step(row))
    recorder.close()
    return read_recording(tmp_path / "source.rrd")


# ------------------------------------------------------------------ arguments


def test_every_parameter_has_a_default_that_can_be_left_out():
    args = parse_args(["--recording", "a", "--task-config", "b"])
    assert args.appearance_seed is None
    assert args.out == "runs"
    assert args.num_envs is None
    assert args.num_steps is None
    assert args.video_env is None
    assert args.video_encoding is None
    assert args.sensor_config is None
    assert args.tag is None


def test_a_variant_is_named_by_its_seed():
    """The tag is what a reader maps back to a draw, so it carries the seed and not an index."""
    assert variant_tag(7) == "replay-look-7"
    assert variant_tag(None) == "replay-recorded-look"


# ------------------------------------------------------------------ the recording


def test_the_observation_blocks_are_read_off_the_recording_s_own_columns(tmp_path):
    recording = _recording(tmp_path)
    assert observation_blocks_of(recording) == BLOCKS


def test_the_bodies_are_the_pose_channels_the_recording_declares(tmp_path):
    recording = _recording(tmp_path)
    assert pose_bodies(recording) == BODIES
    assert not pose_bodies(_recording(tmp_path / "none", bodies=()))


def test_a_row_is_copied_channel_for_channel(tmp_path):
    """The replay changes what the scene looks like and not what it did, so every column is the recorded one."""
    recording = _recording(tmp_path, rows=4)
    for row in range(4):
        snapshot = _snapshot(recording, row, BLOCKS)
        for path, channel in (
            (STATE_JOINT, "joint_position"),
            (STATE_GRIPPER, "gripper_position"),
            (ACTION_JOINT, "action_joint"),
            (ACTION_GRIPPER, "action_gripper"),
        ):
            np.testing.assert_array_equal(getattr(snapshot, channel), recording.channel(path)[row])
        for body in BODIES:
            np.testing.assert_array_equal(snapshot.scene_pose[body], recording.channel(scene_path(body))[row])


def test_the_observation_a_row_carries_is_its_blocks_concatenated(tmp_path):
    recording = _recording(tmp_path, rows=2)
    snapshot = _snapshot(recording, 1, BLOCKS)
    assert snapshot.observation_blocks == BLOCKS
    assert snapshot.observation.shape == (ENVS, 3)
    np.testing.assert_array_equal(
        snapshot.observation[:, 0], recording.channel(observation_path("policy.joint_pos_rel"))[1, :, 0]
    )
    np.testing.assert_array_equal(
        snapshot.observation[:, 2], recording.channel(observation_path("policy.side_command"))[1, :, 0]
    )


def test_a_recording_without_tool_poses_carries_none(tmp_path):
    recording = _recording(tmp_path, rows=1)
    snapshot = _snapshot(recording, 0, BLOCKS)
    assert snapshot.ee_state is None and snapshot.ee_action is None


# ------------------------------------------------------------------ frame worlds


def test_frame_worlds_defaults_to_the_recording_s_own_choice(tmp_path):
    recording = _recording(tmp_path, rows=1)
    assert frame_worlds(None, ENVS, recording) == (recording.schema.frame_envs, recording.env_index)
    assert frame_worlds("all", ENVS, recording) == (ENVS, recording.env_index)
    assert frame_worlds("1", ENVS, recording) == (1, 1)


def test_a_world_the_run_does_not_have_is_refused(tmp_path):
    recording = _recording(tmp_path, rows=1)
    with pytest.raises(RecordingError, match="no world whose frames could be kept"):
        frame_worlds(str(ENVS), ENVS, recording)


# ------------------------------------------------------------------ episodes


def test_an_episode_record_carries_the_trial_the_seed_and_the_outcome():
    event = EpisodeEvent(
        env_id=2,
        index=5,
        length=310,
        success=True,
        extra={"steps": 310, "total_return": 28.0, "first_success_step": 118, "terminated": True, "seed": 1043, "trial": 9},
        step=309,
    )
    record = _episode_record(event, 3)
    assert (record.env_id, record.episode, record.steps, record.success) == (2, 3, 310, True)
    assert (record.first_success_step, record.terminated, record.truncated) == (118, True, False)
    assert record.extra == {"seed": 1043, "trial": 9}


# ------------------------------------------------------------------ refusals


def test_a_path_with_no_recording_in_it_is_refused(tmp_path):
    assert main(["--recording", str(tmp_path / "nowhere"), "--task-config", "x.yml"]) == EXIT_USAGE


def test_a_recording_with_no_poses_is_refused_by_name(tmp_path, capsys):
    """The one thing a replay cannot invent: where everything was."""
    source = _recording(tmp_path, rows=2, bodies=())
    assert main(["--recording", str(source.path), "--task-config", "x.yml"]) == EXIT_USAGE
    assert "holds no scene poses" in capsys.readouterr().err


def test_a_recording_with_neither_frames_nor_a_declaration_is_refused_by_name(tmp_path, capsys):
    """Nothing to draw: no frames kept, and no statement of the views a drawing would rebuild them through.

    That is a run made with `--no-video`, which still declared its cameras in its *config* and recorded none of them in
    the file — so a replay has a geometry and no idea what to look through. A state-only collection is the other case
    and is drawn (`test_a_frames_less_recording_is_drawn_again` below).
    """
    source = _recording(tmp_path, rows=2)
    assert main(["--recording", str(source.path), "--task-config", "x.yml"]) == EXIT_USAGE
    assert "declares no camera views" in capsys.readouterr().err


def test_a_frames_less_recording_declares_the_views_a_drawing_rebuilds(tmp_path):
    """The two readings of one recording, which are not the same list.

    `frame_views` is what the file *holds* frames of, and it is empty for a state-only collection; `declared_views` is
    what the run *stated*, read out of its identity because the schema has no frames to name a view by. A replay needs
    both: the first to know whether it is finishing a collection or re-drawing one, the second to know what to build.
    """
    from tools.replay_render import declared_views, frame_views

    staged = _recording(tmp_path / "state", rows=2, declared=("wrist", "scene"))
    assert frame_views(staged) == (), "a state-only recording keeps no frames"
    assert declared_views(staged) == ("wrist", "scene"), "the run's own statement was lost"

    drawn = _recording(tmp_path / "drawn", rows=2, cameras={"wrist": ("rgb",)})
    assert frame_views(drawn) == ("wrist",), "a recording with frames names them in its schema"
    assert declared_views(drawn) == (), "this recording's run stated nothing about cameras"

    assert declared_views(_recording(tmp_path / "plain", rows=1)) == (), "no identity entry means no declaration"


def test_a_frames_less_recording_is_gated_on_geometry_and_not_on_the_spec_hash(tmp_path, capsys):
    """The gate a state-only collection meets, and why it cannot be the ordinary one.

    A full `spec_hash` covers the MDP's camera observation group, and a state-only run has none — so the two steps can
    never agree there, by construction. A frames-less recording is therefore gated on `geometry_hash` *and* on the views
    it declared, and a file that states neither is refused rather than drawn against a scene nobody can vouch for.
    """
    from tools.replay_render import check_scene

    staged = _recording(tmp_path, rows=2, declared=("wrist",))
    # The unit recording states `spec_hash` and no geometry hash, which is the shape of a file written before the
    # second number existed.
    with pytest.raises(Exception, match="keeps no frames and states no geometry hash"):
        check_scene(_FakeEnv(), staged, [])

    # With the geometry stated and the declared view absent from the scene, the refusal names the view.
    declared_only = _recording(tmp_path / "geo", rows=2, declared=("scene",))
    declared_only.identity["geometry_hash"] = "deadbeef"
    with pytest.raises(Exception, match="declares camera view"):
        check_scene(_FakeEnv(views=("wrist",)), declared_only, [])


class _FakeEnv:
    """The two answers `check_scene` reads off a built environment, without building one."""

    def __init__(self, *, views=("wrist",), geometry="deadbeef"):
        self.scene = _FakeScene(views)
        self.spec = _FakeSpec(geometry)


class _FakeScene:
    def __init__(self, views):
        self._keys = [f"camera_{view}" for view in views]

    def keys(self):
        return list(self._keys)


class _FakeSpec:
    def __init__(self, geometry):
        self._geometry = geometry

    def geometry_hash(self):
        return self._geometry

    def spec_hash(self):
        return "abc123"


def test_one_tag_beside_several_appearances_is_refused_by_name(tmp_path, capsys):
    """A run directory is named by its stamp and its tag, so one tag for several runs is one directory for several."""
    source = _recording(tmp_path, rows=2, cameras={"wrist": ("rgb",)})
    code = main(
        [
            "--recording",
            str(source.path),
            "--task-config",
            "examples/configs/move-cup-appearance.yml",
            "--appearance-seed",
            "7",
            "--appearance-seed",
            "8",
            "--tag",
            "one-name",
        ]
    )
    assert code == EXIT_USAGE
    assert "one directory for several runs" in capsys.readouterr().err


def test_every_replay_row_invalidates_transforms_before_updates_and_reads(monkeypatch) -> None:
    """Each replay row changes poses without increasing the physics-step count.

    The renderer must be invalidated on every row before any camera is read. Recording the
    actual frame read catches a reset performed after rendering; two views and three rows
    catch invalidation performed only once or between cameras.
    """
    order: list[tuple[str, str | int]] = []
    row_index = 0

    class _Context:
        def reset_transform_cadence(self) -> None:
            order.append(("cadence", row_index))

    env = SimpleNamespace(scene=SimpleNamespace(sim=SimpleNamespace(render_context=_Context())))

    class _Sensor:
        def __init__(self, view: str, period: float) -> None:
            self.view = view
            self.cfg = SimpleNamespace(update_period=period)

        def update(self, period: float) -> None:
            assert period == self.cfg.update_period
            order.append(("update", self.view))

    sensors = {"scene": _Sensor("scene", 0.0), "wrist": _Sensor("wrist", 1.0 / 30.0)}
    data_types = {"scene": ("rgb",), "wrist": ("rgb", "depth")}
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def read_frame(sensor: _Sensor) -> tuple[np.ndarray, np.ndarray]:
        order.append(("read", sensor.view))
        rgb = np.full((1, 2, 2, 3), row_index, dtype=np.uint8)
        depth = np.full((1, 2, 2), row_index, dtype=np.float32)
        frames[sensor.view] = (rgb, depth)
        return rgb, depth

    monkeypatch.setattr(replay_render_scene, "frames_from_sensor", read_frame)

    for row_index in range(3):
        drawn = replay_render_scene._draw_frames(env, sensors, data_types)
        assert drawn["scene"] is frames["scene"][0]
        assert drawn["wrist"][0] is frames["wrist"][0]
        assert drawn["wrist"][1] is frames["wrist"][1]
        np.testing.assert_array_equal(drawn["scene"], np.full((1, 2, 2, 3), row_index, dtype=np.uint8))

    assert order == [
        item
        for row in range(3)
        for item in (
            ("cadence", row),
            ("update", "scene"),
            ("read", "scene"),
            ("update", "wrist"),
            ("read", "wrist"),
        )
    ]



def test_negative_warmup_is_rejected_before_loading_a_recording(capsys):
    assert main(["--recording","missing","--task-config","missing","--warmup-frames","-1"])==EXIT_USAGE
    assert "warmup" in capsys.readouterr().err

def test_nonrigid_replay_hook_runs_after_rigid_state_writes(tmp_path):
    import torch
    from types import SimpleNamespace
    recording=_recording(tmp_path,rows=1)
    order=[]
    class Body:
        def write_joint_position_to_sim_index(self,**kwargs):order.append('joints')
        def write_root_link_pose_to_sim_index(self,**kwargs):order.append('pose')
    env=SimpleNamespace(num_envs=ENVS,device='cpu',finger_joint_ids=(3,4),
        arm_joint_ids_torch=torch.arange(JOINTS),scene={name:Body() for name in BODIES},
        restore_recorded_observations=lambda r,row:order.append(('material',r is recording,row)))
    replay_render_scene._write_poses(env,recording,0,BODIES)
    assert order==['joints',*['pose']*len(BODIES),('material',True,0)]


def test_failed_replay_closes_run_as_incomplete(tmp_path, monkeypatch):
    import json
    import tools.replay_render as cli
    _recording(tmp_path, rows=1, declared=("scene",))
    closed = []
    cfg = SimpleNamespace(to_dict=lambda: {}, sensors=SimpleNamespace(pad_entries=lambda: ()))
    sheet = SimpleNamespace(task_id="replay-unit", build=lambda: cfg)
    monkeypatch.setattr(cli, "read_task_config", lambda path: sheet)
    monkeypatch.setattr(cli, "resolve_cameras", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "InstanceCfg", lambda **kw: SimpleNamespace(
        apply=lambda cfg: None, as_dict=lambda: kw))
    monkeypatch.setattr(cli, "load_env", lambda name: lambda cfg: SimpleNamespace(
        close=lambda: closed.append(True)))
    monkeypatch.setattr(cli, "check_scene", lambda *a: None)
    def fail(*args, **kwargs):
        raise RuntimeError("render operation failed")
    monkeypatch.setattr(cli, "replay", fail)
    out = tmp_path / "runs"
    assert cli.main(["--recording", str(tmp_path / "source.rrd"),
                     "--task-config", "ignored.yml", "--out", str(out)]) == EXIT_USAGE
    summaries = list(out.rglob("summary.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text())["complete"] is False
    assert closed == [True]


def test_a_frame_draw_tells_the_renderer_the_scene_moved_before_it_reads(monkeypatch) -> None:
    """A replay takes no steps, and a backend's copy of the scene is synced once per *physics* step.

    The render context dedupes that sync on the step count (`RenderContext.update_transforms`), so a caller that moves
    the scene without stepping — which is the whole of what a replay is — has to clear the cadence, or every frame after
    the first is the first one's picture again. The order is the assertion: a cadence cleared *after* the read would
    leave this row's frame stale, which is the shape the bug had.

    Measured through the tool under ``renderer: ovrtx``, over the scene view and two rows whose table stands 50 mm
    apart: the frames change over **0.0008 %** of it without the call — a handful of pixels of the backend's own noise —
    and **6.50 %** of it with (``docs/11-recording`` §9).
    """
    order: list[str] = []

    class _Context:
        def reset_transform_cadence(self) -> None:
            order.append("cadence")

    class _Sim:
        render_context = _Context()

    class _Scene:
        sim = _Sim()

    class _Env:
        scene = _Scene()

    class _Sensor:
        cfg = SimpleNamespace(update_period=0.0)

        def update(self, period: float) -> None:
            order.append("update")

    frame = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(replay_render_scene, "frames_from_sensor", lambda sensor: (frame, None))

    drawn = replay_render_scene._draw_frames(_Env(), {"scene": _Sensor()}, {"scene": ("rgb",)})

    assert order == ["cadence", "update"], "the cadence has to be cleared before this row's frame is read"
    assert drawn["scene"] is frame
