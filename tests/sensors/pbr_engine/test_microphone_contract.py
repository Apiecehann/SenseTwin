"""Core microphone records stay passive, finite and physics-independent."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import subprocess
import sys

import pytest

from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneError,
    MicrophoneFrame,
    MicrophonePose,
    MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)


def _pose(**changes):
    values = dict(position=(0.1, -0.2, 0.3),
                  quaternion_xyzw=(0.0, 0.0, 0.0, 1.0))
    values.update(changes)
    return MicrophonePose(**values)


def test_a_static_microphone_has_a_world_pose():
    spec = MicrophoneSpec("mic", _pose())
    assert spec.id == "mic"
    assert spec.parent_id == ""
    assert spec.pose.position == (0.1, -0.2, 0.3)


def test_an_attached_microphone_states_its_parent_and_local_pose():
    spec = MicrophoneSpec("wrist", _pose(), parent_id="gripper")
    assert spec.parent_id == "gripper"
    assert spec.pose.quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)


def test_a_frame_carries_one_pose_per_microphone_in_declared_order():
    frame = MicrophoneFrame(0.25, (_pose(), _pose(position=(1.0, 0.0, 0.0))))
    assert frame.time_s == 0.25
    assert len(frame.poses) == 2


@pytest.mark.parametrize("value", ("", " ", "two words", None, 7))
def test_microphone_identity_is_a_non_empty_name(value):
    with pytest.raises(MicrophoneError, match="id"):
        MicrophoneSpec(value)


@pytest.mark.parametrize("position", (
    (0.0, 0.0), (0.0, 0.0, float("nan")), (0.0, float("inf"), 0.0),
))
def test_microphone_position_must_be_a_finite_triple(position):
    with pytest.raises(MicrophoneError, match="position"):
        _pose(position=position)


@pytest.mark.parametrize("quaternion", (
    (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 2.0),
    (0.0, 0.0, float("nan"), 1.0), (0.0, 0.0, 1.0),
))
def test_microphone_quaternion_must_be_finite_and_unit(quaternion):
    with pytest.raises(MicrophoneError, match="quaternion"):
        _pose(quaternion_xyzw=quaternion)


@pytest.mark.parametrize("time_s", (-0.01, float("nan"), float("inf")))
def test_microphone_frame_time_must_be_finite_and_non_negative(time_s):
    with pytest.raises(MicrophoneError, match="time"):
        MicrophoneFrame(time_s, (_pose(),))


def test_microphone_records_are_frozen():
    with pytest.raises(FrozenInstanceError):
        _pose().position = (0.0, 0.0, 0.0)


def test_observation_microphone_fields_default_to_empty_tuples():
    observation = CausalSceneObservation("impact", 1.0, 48000, 1)
    assert observation.microphones == ()
    assert observation.microphone_frames == ()


def test_observation_retains_microphone_payload_objects():
    microphones = (MicrophoneSpec("mic"),)
    frames = (MicrophoneFrame(0.0, (_pose(),)),)
    observation = CausalSceneObservation(
        "impact", 1.0, 48000, 1,
        microphones=microphones, microphone_frames=frames,
    )
    assert observation.microphones is microphones
    assert observation.microphone_frames is frames


def test_importing_core_microphone_does_not_import_physics():
    code = (
        "import sys\n"
        "import sensetwin.sensors.audio.pbr_engine.core.microphone\n"
        "bad = [name for name in sys.modules "
        "if name.startswith('sensetwin.sensors.audio.pbr_engine.physics')]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
