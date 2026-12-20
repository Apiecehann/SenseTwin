"""Streamed group frames reuse immutable specs without retaining history."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from io import StringIO
import json
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from sensetwin.learning.visualization.observation_stream import (
    OrderedStreamReader, _restore,
)
from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.learning.visualization.replay_observation import _json_default
from sensetwin.learning.visualization.replay_observation import (
    _stream_records,
)
from sensetwin.learning.visualization.replay_audio import (
    save_observation_artifact,
)
from sensetwin.learning.visualization.observation_writer import _audio_blocks
from sensetwin.sensors.audio.microphone_models import resolve_microphone
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneSpec
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
)


def _objects():
    port = PortSpec("hit", "point", radius_m=0.01)
    objects = []
    for index, name in enumerate(("specimen", "table")):
        elements = (
            ElementSpec("plate", "plate", "wood",
                        (0.3 + index, 0.2, 0.01), boundary="free",
                        thickness_m=0.01,
                        ports=(port,)),
            ElementSpec("block", "solid", "wood",
                        (0.03, 0.02 + index, 0.01), boundary="free",
                        ports=(port,)),
        )
        spec = AssemblySpec(elements, (), name=name)
        objects.append(GroupObject(name, spec, 1.0 + index,
                                   is_static=bool(index)))
    return tuple(objects)


def _frame(index, objects):
    members = tuple(replace(
        member, pose=ObjectPose((index / 100.0, member_index / 1000.0, 0.0)))
        for member_index, member in enumerate(objects))
    return GroupObjectFrame(index / 10.0, members)


def _rows(frames):
    rows = [{"kind": "frame", "value": _json_default(frame, {})}
            for frame in frames]
    return json.loads(json.dumps(rows, default=lambda value: _json_default(
        value, {})))


def _reader(rows, arrays=None):
    source = StringIO("".join(json.dumps(row) + "\n" for row in rows))
    return OrderedStreamReader(source, {} if arrays is None else arrays)


def _timed_reader(count, objects):
    frames = (_frame(0, objects),) + tuple(
        _frame(index, objects) for index in range(1, count + 1))
    reader = _reader(_rows(frames))
    reader.frames(0, 4800)
    return reader, (count + 1) * 4800


def test_streamed_frames_equal_generic_restore_values_and_hashes():
    objects = _objects()
    frames = tuple(_frame(index, objects) for index in range(5))
    frames = frames[:2] + (replace(frames[1], time_s=0.2),) + frames[3:]
    rows = _rows(frames)
    expected = tuple(_restore(row["value"], {}) for row in rows)
    actual = _reader(rows).frames(0, 48000)
    assert actual == expected
    assert tuple(map(hash, actual)) == tuple(map(hash, expected))
    assert actual[0].objects[0].spec is actual[1].objects[0].spec
    assert actual[0].objects[0] is not actual[1].objects[0]
    assert actual[1].objects[0] is actual[2].objects[0]


def test_streamed_frames_preserve_frozen_mutation_isolation():
    objects = _objects()
    source_pose = objects[0].pose
    actual = _reader(_rows((_frame(0, objects), _frame(1, objects)))).frames(
        0, 9600)
    assert objects[0].pose is source_pose
    with pytest.raises(FrozenInstanceError):
        actual[0].time_s = 2.0
    with pytest.raises(FrozenInstanceError):
        actual[1].objects[0].mass_kg = 9.0
    with pytest.raises(FrozenInstanceError):
        actual[1].objects[0].pose.position = (9.0, 9.0, 9.0)


def test_streamed_frames_preserve_read_only_pose_arrays():
    objects = _objects()
    position = np.array((1.0, 2.0, 3.0))
    position.flags.writeable = False
    posed = replace(objects[0], pose=ObjectPose(position))
    frames = (_frame(0, objects), GroupObjectFrame(0.1, (posed, objects[1])))
    actual = _reader(_rows(frames), {"array_0": position}).frames(0, 9600)
    restored = actual[1].objects[0].pose.position
    assert restored is position
    assert not restored.flags.writeable
    with pytest.raises(ValueError):
        restored[0] = 4.0


def test_artifact_overlapping_windows_preserve_frame_values_and_hashes(
        tmp_path):
    objects = _objects()
    frames = tuple(_frame(index, objects) for index in range(11))
    source = CausalSceneObservation(
        mechanism_kind="group_impact", duration_s=1.0, n_samples=48000,
        seed=7, group_objects=objects, group_object_frames=frames)
    path = tmp_path / "frames.npz"
    save_observation_artifact(
        source, path, stream_records=iter(_stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))
    with open_observation_artifact(path, core_s=0.5, pre_roll_s=0.2,
                                   tail_s=0.2) as reader:
        windows = tuple(reader.iter_windows())
    for window in windows:
        first = window.pre_roll_start_sample
        last = window.tail_stop_sample
        expected = tuple(replace(
            frame, time_s=(round(frame.time_s * 48000) - first) / 48000.0)
            for frame in frames if first <= round(frame.time_s * 48000) < last)
        actual = window.observation.group_object_frames
        assert actual == expected
        assert tuple(map(hash, actual)) == tuple(map(hash, expected))


def test_streamed_frames_accept_equivalent_defaults_with_new_poses():
    rows = _rows((_frame(0, _objects()), _frame(1, _objects())))
    del rows[1]["value"]["fields"]["objects"][0]["fields"]["actuated"]
    expected = tuple(_restore(row["value"], {}) for row in rows)
    actual = _reader(rows).frames(0, 9600)
    assert actual == expected
    assert tuple(map(hash, actual)) == tuple(map(hash, expected))


def test_streamed_frames_restore_changed_member_spec_per_record():
    rows = _rows((_frame(0, _objects()), _frame(1, _objects()),
                  _frame(2, _objects())))
    rows[1]["value"]["fields"]["objects"][0]["fields"]["mass_kg"] = 99.0
    expected = tuple(_restore(row["value"], {}) for row in rows)
    actual = _reader(rows).frames(0, 14400)
    assert actual == expected
    assert tuple(map(hash, actual)) == tuple(map(hash, expected))
    assert actual[1].objects[0] is not actual[0].objects[0]
    assert actual[2].objects[0].spec is actual[0].objects[0].spec


def test_late_frame_window_matches_generic_restore(tmp_path):
    objects = _objects()
    frames = tuple(_frame(index, objects) for index in range(191))
    model = resolve_microphone("empirical_reference", {"gain_db": 7.5})
    mic = MicrophoneSpec("probe", model=model)
    source = CausalSceneObservation(
        mechanism_kind="group_impact", duration_s=19.0, n_samples=19 * 48000,
        seed=7, microphones=(mic,), microphone_seed=41,
        group_objects=objects, group_object_frames=frames)
    path = tmp_path / "late_frames.npz"
    save_observation_artifact(
        source, path, stream_records=iter(_stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))
    first, last = 12 * 48000, 18 * 48000
    with open_observation_artifact(path) as generic:
        rows = generic._stream._next("frame", first, last)
        selected = sorted({0, len(rows) // 2, len(rows) - 1})
        expected = {index: _restore(rows[index], generic._arrays)
                    for index in selected}
    with open_observation_artifact(path) as reader:
        assert reader.scene.microphones == (mic,)
        assert reader.scene.microphone_seed == 41
        actual = reader.stream_frames(first, last)
        following = reader.stream_frames(last, 19 * 48000)
    assert following == frames[180:190]
    assert actual == frames[120:180]
    assert len(actual) == len(rows) > 0
    for index in selected:
        assert actual[index] == expected[index]
        assert hash(actual[index]) == hash(expected[index])


@pytest.mark.parametrize("mutate", (
    lambda row: row["value"]["fields"]["objects"][0]["fields"].update(
        id="unknown"),
    lambda row: row["value"]["fields"]["objects"][1]["fields"].update(
        id="specimen"),
    lambda row: row["value"]["fields"]["objects"].pop(),
    lambda row: row["value"]["fields"]["objects"][0]["fields"]["pose"][
        "fields"].update(position=(0.0, 0.0)),
    lambda row: row["value"]["fields"].update(time_s=-1.0),
    lambda row: row["value"]["fields"].update(objects={}),
    lambda row: row["value"]["fields"]["objects"][0]["fields"].update(
        extra=True),
    lambda row: row["value"]["fields"]["objects"][0]["fields"]["spec"].update(
        __type__="PortSpec"),
    lambda row: row["value"].update(__type__="UnknownFrame"),
))
def test_streamed_frames_reject_invalid_records(mutate):
    rows = _rows((_frame(0, _objects()), _frame(1, _objects())))
    mutate(rows[1])
    with pytest.raises(ValueError):
        _reader(rows).frames(0, 9600)


def test_streamed_frames_reject_invalid_json():
    reader = OrderedStreamReader(StringIO("{not-json}\n"), {})
    with pytest.raises(ValueError):
        reader.frames(0, 4800)


def test_streamed_frame_restore_scales_linearly():
    objects = _objects()
    timings = {}
    for count in (1, 2, 4, 8):
        samples = []
        for _ in range(5):
            reader, last = _timed_reader(count, objects)
            start = perf_counter()
            assert len(reader.frames(4800, last)) == count
            samples.append(perf_counter() - start)
        timings[count] = median(samples)
    slope = np.polyfit(np.log2((1, 2, 4, 8)),
                       np.log2(tuple(timings.values())), 1)[0]
    per_frame = [timings[count] / count for count in timings]
    assert 0.75 <= slope <= 1.25
    assert max(per_frame) / min(per_frame) < 2.5
    print(f"frame restore timings={timings}, log2 slope={slope:.3f}")


def test_streamed_frame_reuse_keeps_only_base_specs_and_window_buffer():
    objects = _objects()
    reader = _reader(_rows(tuple(_frame(index, objects)
                                 for index in range(32))))
    for index in range(4):
        frames = reader.frames(index * 4800, (index + 1) * 4800)
        assert len(frames) == 1
        assert len(reader.buffers["frame"]) == 1
        assert len(reader._frame_bases.objects) == len(objects)
        assert len(reader._frame_bases.signatures) == len(objects)
