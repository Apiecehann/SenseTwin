"""The recording vocabulary: what a file's columns are, and what it refuses to describe.

This module needs no rerun SDK, which is the point of the schema being strings and dataclasses: the agreement between
a recorder and a reader is checkable before either of them touches a file.
"""

from __future__ import annotations

import json

import pytest

from export.episode import ArmSpec, ObservationBlock, RobotSpec
from recording.schema import (
    ACTION_GRIPPER,
    ACTION_JOINT,
    ACTION_POSE,
    ENCODING_JPEG,
    ENCODING_RAW,
    EPISODE_EVENT,
    EPISODE_ROW,
    LAYOUT_POSE,
    ROLE_ACTION,
    ROLE_OBSERVATION,
    ROLE_SCENE,
    ROLE_STATE,
    RUN_SCHEMA,
    SCENE_POSE_WIDTH,
    SCHEMA_VERSION,
    STATE_GRIPPER,
    STATE_JOINT,
    STATE_POSE,
    TIMELINE_STEP,
    CameraSpec,
    ChannelSpec,
    EpisodeEvent,
    RunSchema,
    build_schema,
    camera_path,
    observation_path,
    scene_path,
)


def _robot(arms: int = 1) -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=tuple(
            ArmSpec(
                name=f"arm{i}",
                joint_names=tuple(f"arm{i}_joint{j}" for j in range(3)),
                gripper_joint_names=(f"arm{i}_finger_a", f"arm{i}_finger_b"),
                gripper_command_names=("gripper",),
                ee_body=f"arm{i}_hand",
            )
            for i in range(arms)
        ),
    )


def _schema(**overrides) -> RunSchema:
    settings = {"fps": 30.0, "num_envs": 4, "task": "demo"}
    settings.update(overrides)
    return build_schema(_robot(), **settings)


# ------------------------------------------------------------------ paths


def test_a_camera_view_names_its_two_entities():
    assert camera_path("wrist", "rgb") == "cameras/wrist/image"
    assert camera_path("wrist", "depth") == "cameras/wrist/depth"


def test_a_scene_body_names_its_pose_entity():
    assert scene_path("table") == "scene/table/pose"
    assert scene_path("Cup_red") == "scene/Cup_red/pose"


@pytest.mark.parametrize("body", ["", "table/leg"])
def test_a_body_that_cannot_be_an_entity_path_is_refused(body):
    with pytest.raises(ValueError, match="entity path"):
        scene_path(body)


@pytest.mark.parametrize("view", ["", "a/b"])
def test_a_view_that_cannot_be_an_entity_path_is_refused(view):
    with pytest.raises(ValueError, match="entity path"):
        camera_path(view, "rgb")


def test_a_camera_kind_that_is_neither_colour_nor_depth_is_refused():
    with pytest.raises(ValueError, match="camera kind"):
        camera_path("wrist", "image")


@pytest.mark.parametrize("block", ["", "policy/cup"])
def test_an_observation_block_that_cannot_be_an_entity_path_is_refused(block):
    with pytest.raises(ValueError, match="entity path"):
        observation_path(block)


def test_an_observation_block_names_one_entity():
    assert observation_path("privileged.cup_pos_in_base") == "observation/privileged.cup_pos_in_base"


# ------------------------------------------------------------------ channels and cameras


def test_a_channel_whose_names_do_not_cover_its_width_is_refused():
    with pytest.raises(ValueError, match="names 2 of them"):
        ChannelSpec(path="a/b", name="b", role=ROLE_STATE, width=3, names=("x", "y"))


def test_a_channel_with_no_columns_is_refused():
    with pytest.raises(ValueError, match="0 column"):
        ChannelSpec(path="a/b", name="b", role=ROLE_STATE, width=0)


def test_a_channel_role_that_is_not_a_state_action_or_observation_is_refused():
    with pytest.raises(ValueError, match="which is not a state"):
        ChannelSpec(path="a/b", name="b", role="telemetry", width=1)


def test_a_channel_layout_that_is_neither_flat_nor_a_pose_is_refused():
    with pytest.raises(ValueError, match="neither flat"):
        ChannelSpec(path="a/b", name="b", role=ROLE_STATE, width=1, layout="quaternion")


def test_a_camera_with_no_data_type_is_refused():
    with pytest.raises(ValueError, match="no data type"):
        CameraSpec(view="wrist", data_types=())


def test_a_camera_data_type_that_is_not_colour_or_depth_is_refused():
    with pytest.raises(ValueError, match="not in"):
        CameraSpec(view="wrist", data_types=("rgb", "normals"))


def test_a_camera_encoding_that_is_neither_jpeg_nor_raw_is_refused():
    with pytest.raises(ValueError, match="frame encoding"):
        CameraSpec(view="wrist", data_types=("rgb",), encoding="webp")


def test_a_camera_defaults_to_jpeg_and_says_which_entities_it_has():
    camera = CameraSpec(view="wrist", data_types=("rgb", "depth"))
    assert camera.encoding == ENCODING_JPEG
    assert camera.rgb_path == "cameras/wrist/image"
    assert camera.depth_path == "cameras/wrist/depth"
    assert CameraSpec(view="wrist", data_types=("depth",)).rgb_path is None


def test_a_camera_survives_being_written_and_read():
    camera = CameraSpec(view="scene", data_types=("rgb",), encoding=ENCODING_RAW)
    assert CameraSpec.from_dict(camera.to_dict()) == camera


def test_a_camera_carries_the_lens_its_frames_were_drawn_through():
    """A pixel's meaning depends on the projection it was recorded through, and a picture cannot state its own.

    The lens is stored as the tier's own dictionary rather than as a `LensModel`, so a reader can describe a recording
    without importing the camera tier — and so the schema survives a tier that has grown a mode since the file was
    written. What the assertions below are for: a shifted principal point and a distortion are *not* recoverable from
    the frames, so a recording that dropped them would be a file whose pictures could not be reprojected or trained on
    honestly.
    """
    lens = {
        "mode": "fisheye_equidistant",
        "focal_length": 1.0,
        "horizontal_aperture": 0.5,
        "width": 480,
        "height": 270,
        "principal_point": [200.0, 120.0],
        "distortion": {"radial": [0.0, 0.0, 0.0], "tangential": [0.0, 0.0], "polynomial": [0.02, -0.004]},
        "angular_limit_deg": 100.0,
    }
    camera = CameraSpec(view="wrist", data_types=("rgb",), lens=lens)
    assert camera.lens == lens
    assert CameraSpec.from_dict(camera.to_dict()) == camera
    assert camera.to_dict()["lens"] == lens

    # A recording from before the field existed reads as one that did not say, and a view with no lens keeps that shape.
    assert CameraSpec(view="wrist", data_types=("rgb",)).lens is None
    assert CameraSpec.from_dict({"view": "wrist", "data_types": ["rgb"]}).lens is None
    assert CameraSpec.from_dict(camera.to_dict()).to_dict() == camera.to_dict()


def test_a_lens_that_is_not_a_serializable_mapping_is_refused():
    """The schema is written as text and read back, so a lens that does not survive that is refused where it is set."""
    with pytest.raises(ValueError, match="not a mapping"):
        CameraSpec(view="wrist", data_types=("rgb",), lens=[("mode", "perspective")])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a mapping"):
        CameraSpec(view="wrist", data_types=("rgb",), lens={1: "perspective"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="JSON-serializable"):
        CameraSpec(view="wrist", data_types=("rgb",), lens={"width": object()})


# ------------------------------------------------------------------ the schema


def test_the_schema_names_the_robot_s_own_joint_names_under_the_arm_prefix():
    schema = _schema()
    channels = {channel.path: channel for channel in schema.channels}
    assert channels[STATE_JOINT].names == ("arm0.arm0_joint0", "arm0.arm0_joint1", "arm0.arm0_joint2")
    assert channels[STATE_GRIPPER].names == ("arm0.arm0_finger_a", "arm0.arm0_finger_b")
    assert channels[ACTION_GRIPPER].names == ("arm0.gripper",)
    assert channels[STATE_JOINT].role == ROLE_STATE
    assert channels[ACTION_JOINT].role == ROLE_ACTION


def test_a_recording_of_tool_poses_has_two_extra_channels_of_seven_per_arm():
    schema = _schema(record_ee=True)
    channels = {channel.path: channel for channel in schema.channels}
    assert channels[STATE_POSE].width == 7
    assert channels[STATE_POSE].layout == LAYOUT_POSE
    assert channels[ACTION_POSE].width == 7
    assert STATE_POSE not in {channel.path for channel in _schema().channels}


def test_a_bimanual_recording_carries_both_arms_in_one_channel():
    schema = build_schema(_robot(arms=2), fps=30.0, num_envs=2, record_ee=True)
    channels = {channel.path: channel for channel in schema.channels}
    assert channels[STATE_POSE].width == 14
    assert channels[STATE_JOINT].names[:3] == ("arm0.arm0_joint0", "arm0.arm0_joint1", "arm0.arm0_joint2")
    assert channels[STATE_JOINT].names[3:] == ("arm1.arm1_joint0", "arm1.arm1_joint1", "arm1.arm1_joint2")


def test_every_scene_body_gets_one_pose_channel_of_its_own():
    """One channel per body, named, because a replay asks for a body and not for a column offset."""
    schema = _schema(scene_bodies=("robot", "table", "Cup_red"))
    scene = [channel for channel in schema.channels if channel.role == ROLE_SCENE]
    assert [channel.path for channel in scene] == ["scene/robot/pose", "scene/table/pose", "scene/Cup_red/pose"]
    assert [channel.name for channel in scene] == ["robot", "table", "Cup_red"]
    assert {channel.width for channel in scene} == {SCENE_POSE_WIDTH}
    assert {channel.layout for channel in scene} == {LAYOUT_POSE}
    # A pose's columns are the layout's, not one name each: column 3 is the quaternion's x under `LAYOUT_POSE`.
    assert all(not channel.names for channel in scene)


def test_a_recording_with_no_scene_behind_it_carries_no_pose_channel():
    assert not [channel for channel in _schema().channels if channel.role == ROLE_SCENE]


def test_one_body_declared_twice_is_refused():
    """Two channels for one body would be two answers to the same question, and a replay would have to pick one."""
    with pytest.raises(ValueError, match="declared twice"):
        _schema(scene_bodies=("robot", "table", "robot"))


def test_a_scene_body_s_pose_survives_the_schema_being_written_and_read():
    schema = _schema(scene_bodies=("robot", "table"))
    restored = RunSchema.from_dict(json.loads(json.dumps(schema.to_dict())))
    assert restored.to_dict() == schema.to_dict()
    assert restored.channel_by_path("scene/table/pose").role == ROLE_SCENE


def test_an_observation_block_becomes_one_channel_of_its_own_width():
    blocks = (
        ObservationBlock(name="privileged.cup_pos_in_base", channels=("x", "y", "z")),
        ObservationBlock(name="policy.goal", channels=("goal",)),
    )
    schema = _schema(observation_blocks=blocks)
    channels = {channel.name: channel for channel in schema.channels}
    assert channels["privileged.cup_pos_in_base"].width == 3
    assert channels["privileged.cup_pos_in_base"].role == ROLE_OBSERVATION
    assert channels["privileged.cup_pos_in_base"].names == ("x", "y", "z")
    assert channels["policy.goal"].width == 1


def test_the_declared_frame_encoding_reaches_every_camera():
    schema = _schema(cameras={"wrist": ("rgb",), "scene": ("rgb", "depth")}, frame_encoding=ENCODING_RAW)
    assert [camera.encoding for camera in schema.cameras] == [ENCODING_RAW, ENCODING_RAW]
    assert schema.camera("scene").data_types == ("rgb", "depth")


def test_a_run_with_no_environments_or_no_rate_is_refused():
    with pytest.raises(ValueError, match="0 environment"):
        _schema(num_envs=0)
    with pytest.raises(ValueError, match="0.0 Hz"):
        _schema(fps=0.0)


def test_a_schema_carries_each_views_lens_and_refuses_one_for_a_view_it_does_not_record():
    """The lens is per *view*, and a lens with no pictures is refused rather than stored.

    A schema that recorded a lens for a view it kept no frames of would describe frames that do not exist — and the
    tempting version of that mistake is real: a run with ``--no-video`` still knows every mount's lens, and writing them
    all down would leave a reader looking for the wrist frames of a state-only recording.
    """
    wrist = {"mode": "perspective", "focal_length": 1.6, "horizontal_aperture": 2.4, "width": 480, "height": 270,
             "principal_point": None, "distortion": {"radial": [0.0, 0.0, 0.0], "tangential": [0.0, 0.0],
                                                      "polynomial": []}, "angular_limit_deg": None}
    schema = _schema(cameras={"wrist": ("rgb",), "scene": ("rgb",)}, lenses={"wrist": wrist})
    assert schema.camera("wrist").lens == wrist
    assert schema.camera("scene").lens is None, "a view with no declared lens says so rather than borrowing one"
    assert RunSchema.from_dict(json.loads(json.dumps(schema.to_dict()))) == schema

    with pytest.raises(ValueError, match="no frames of"):
        _schema(cameras={"wrist": ("rgb",)}, lenses={"head": wrist})
    with pytest.raises(ValueError, match="no frames of"):
        _schema(lenses={"wrist": wrist})


def test_two_channels_at_one_entity_path_are_refused():
    with pytest.raises(ValueError, match="one path holds one block"):
        RunSchema(
            fps=30.0,
            num_envs=1,
            task="",
            robot=_robot().to_dict(),
            channels=(
                ChannelSpec(path=STATE_JOINT, name="a", role=ROLE_STATE, width=1),
                ChannelSpec(path=STATE_JOINT, name="b", role=ROLE_STATE, width=1),
            ),
        )


def test_the_schema_is_found_by_block_name_and_by_path():
    schema = _schema(observation_blocks=(ObservationBlock(name="policy.cup", channels=("x",)),))
    assert schema.channel("policy.cup").path == "observation/policy.cup"
    assert schema.channel_by_path("observation/policy.cup").name == "policy.cup"
    with pytest.raises(KeyError, match="no channel for block"):
        schema.channel("policy.nope")
    with pytest.raises(KeyError, match="no channel at"):
        schema.channel_by_path("observation/nope")
    with pytest.raises(KeyError, match="no camera view"):
        schema.camera("head")


def test_the_schema_survives_being_written_and_read():
    blocks = (ObservationBlock(name="policy.cup", channels=("x", "y")),)
    schema = _schema(observation_blocks=blocks, cameras={"wrist": ("rgb",)}, record_ee=True)
    restored = RunSchema.from_dict(json.loads(json.dumps(schema.to_dict())))
    assert restored == schema
    assert restored.robot_spec == _robot()
    assert restored.version == SCHEMA_VERSION
    assert restored.task == "demo"


def test_the_episode_log_line_carries_what_an_episode_is():
    event = EpisodeEvent(env_id=2, index=7, length=41, success=True, extra={"steps": 41, "total_return": 3.5})
    assert json.loads(json.dumps(event.to_dict())) == {
        "env_id": 2,
        "index": 7,
        "length": 41,
        "success": True,
        "steps": 41,
        "total_return": 3.5,
    }


def test_an_extra_named_after_a_counted_field_is_refused():
    with pytest.raises(ValueError, match="fields the recording counts with"):
        EpisodeEvent(env_id=0, index=0, length=1, success=True, extra={"success": "yes"}).to_dict()


def test_the_entity_paths_the_schema_promises_are_the_ones_it_logs():
    assert RUN_SCHEMA == "run/schema"
    assert TIMELINE_STEP == "step"
    assert EPISODE_ROW == "episodes/row"
    assert EPISODE_EVENT == "episodes/event"
