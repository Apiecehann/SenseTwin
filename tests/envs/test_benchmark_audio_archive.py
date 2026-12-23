"""Exercise A04 recording, deterministic CPU replay and actual media mux."""

from contextlib import ExitStack
from io import BytesIO
import json
import shutil
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench.audio_archive import ARCHIVE, decode
from sensetwin.envs.sim2real_bench.audio_binding import BenchBinding
from sensetwin.envs.sim2real_bench.audio_preview import _PairSession
from sensetwin.envs.sim2real_bench.audio_replay import replay
from sensetwin.envs.sim2real_bench.harness_io import Mp4PipeWriter
from sensetwin.envs.sim2real_bench import audio_archive
from tests.envs.test_benchmark_audio_preview import _preview, _read
from tests.envs.test_benchmark_audio_work import _capture


def _cpu_drive(session, obs, start, *, core_count):
    audio = obs.power_w_48k[:core_count].astype(np.float32)
    session.tail[0] = audio.max()
    return audio[None]


def _record(folder, monkeypatch, verify=True, *, rigid_work="off"):
    monkeypatch.setattr(_PairSession, "render_core", _cpu_drive)
    env, state, contacts = _preview(substeps=4)
    env.task.task_id = "aud_04_spatula_scrape"
    env.task.verify_a04_preview = verify
    env.task.rigid_work = rigid_work
    observer = env._contact_audio_observer
    observer.reset()
    preview = env._preview_audio
    with ExitStack() as stack:
        audio_archive.start(env, folder, stack, False)
        for i in range(3):
            env._episodes[0].context.time_s = i / 30
            env.sim.step += 1
            state.body_qd[0, 1] = 2 * (i == 1)
            contacts.force[0] = np.array((-5, -6, 0, 0, 0, 0)) * bool(i)
            observer.capture_pre_step()
            observer.sample(i / 30, world=0)
            _capture(env, state, contacts)
            env.drain_contact_audio()
            patch = _read(env)
            if verify:
                preview.archive.verify(preview, {"audio:mic": {
                    "values": patch}})
        return audio_archive.finish(env)


def test_record_and_export(tmp_path, monkeypatch):
    archive = _record(tmp_path, monkeypatch)
    audio, info = replay(tmp_path / ARCHIVE, 3)
    assert archive.header["version"] == 3 and info["points"] > 0
    audit = info["rigid_diagnostic"]
    assert audit == archive.cursor.diagnostic()
    assert audit is None
    _, traced = replay(tmp_path / ARCHIVE, 3, rigid_work="trace")
    report = traced["rigid_diagnostic"]
    assert len(report["substeps"]) == 12
    total = sum(p["friction_j"] for p in report["pairs"])
    assert total == pytest.approx(-.1)
    assert info["pressure_max_abs_error"] == info["mel_max_abs_error"] == 0
    assert not audio[:1600].any()
    assert audio[1600:3200].any() and audio[3200] > 0
    writer = Mp4PipeWriter(tmp_path / "video_silent.mp4", 16, 16)
    for _ in range(3):
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.close()
    state = SimpleNamespace(writer=writer)
    audio_archive.export(archive, tmp_path, state)
    details = json.loads((tmp_path / "audio_render.json").read_text())
    assert details["rigid_diagnostic"] is None
    assert state.video == "showcase.mp4"
    sr, pcm = wavfile.read(tmp_path / "audio.wav")
    assert sr == 48000 and pcm.size == 4800
    _verify_mux(tmp_path / "showcase.mp4", pcm)


@pytest.mark.parametrize("level", ["summary", "trace"])
def test_verified_export_level(tmp_path, monkeypatch, level):
    from sensetwin.envs.sim2real_bench import run_hang_mug

    monkeypatch.setattr(run_hang_mug, "_mux", lambda folder: None)
    archive = _record(tmp_path, monkeypatch, rigid_work=level)
    state = SimpleNamespace(writer=SimpleNamespace(frames=3))
    audio_archive.export(archive, tmp_path, state)
    details = json.loads((tmp_path / "audio_render.json").read_text())
    report = details["rigid_diagnostic"]
    assert report["level"] == level
    assert report == archive.cursor.diagnostic()


def _batches(tmp_path, monkeypatch):
    header = _record(tmp_path, monkeypatch).header
    with ZipFile(tmp_path / ARCHIVE) as archive:
        batches = [decode(archive.read(f"{i}.npz"), header, i)
                   for i in range(3)]
    return BenchBinding(header, "trace"), batches


def test_signed_binding_retains_zero_and_immutable_raw(tmp_path, monkeypatch):
    cursor, batches = _batches(tmp_path, monkeypatch)
    quiet = cursor.bind(batches[0])
    assert [len(s.points) for s in quiet.clock] == [0, 0, 2, 0]
    assert quiet.clock[2].points[0].status == "zero_power"
    active = cursor.bind(batches[1])
    assert active.clock[0].start_s == quiet.clock[-1].end_s
    point = active.clock[2].points[0]
    row = active.original_rows[0]
    assert row.sample_time_s == active.clock[2].start_s
    assert point.shapes in row.shape_pairs
    assert not hasattr(row, "port_a")
    assert point.owner.source_id == "pair"
    assert point.signed_work_j is None
    name = "post_relative_velocity_m_s"
    batches[1].contact_points[name].fill(0)
    saved = active.contact_points()[name]
    assert saved.any() and not saved.flags.writeable


def test_positive_work_uses_post_motion(tmp_path, monkeypatch):
    from sensetwin.sensors.audio.automatic_contact_solve import seal

    cursor, batches = _batches(tmp_path, monkeypatch)
    # Synthetic CPU fixture has one occupied substep per control frame.
    for batch in batches:
        points = batch.contact_points
        points["solve_sequence"].fill(batch.capture_sequence - 1)
        seal(points)
    cursor.bind(batches[0])
    data = batches[1].contact_points
    data["post_relative_velocity_m_s"] *= -3
    seal(data)
    active = cursor.bind(batches[1])
    trace = cursor.diagnostic()["substeps"]
    assert trace[6]["pairs"][0]["net_j"] == pytest.approx(.1)
    assert trace[6]["end_s"] == active.clock[2].end_s
    cursor.bind(batches[2])
    assert len(cursor.diagnostic()["substeps"]) == 12


def test_binding_rejects_ambiguous_task_pair(tmp_path, monkeypatch):
    cursor, batches = _batches(tmp_path, monkeypatch)
    cursor.specs["other"] = cursor.specs["pair"]
    with pytest.raises(ValueError, match="ambiguous point ownership"):
            cursor.bind(batches[0])


def _verify_mux(path, pcm):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    data = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-f", "f32le", "-",
    ])
    samples = np.frombuffer(data, dtype="<f4")
    assert np.corrcoef(samples[:pcm.size], pcm)[0, 1] > 0.9


def test_reject_legacy_and_missing_points(tmp_path, monkeypatch):
    path = tmp_path / ARCHIVE
    np.savez(tmp_path / "legacy.npz", friction_json="[]")
    with pytest.raises(ValueError, match="recapture"):
        replay(tmp_path / "legacy.npz", 3)
    _record(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="frame count"):
        replay(path, 2)
    with ZipFile(path) as archive:
        header = json.loads(archive.read("manifest.json"))
        with np.load(BytesIO(archive.read("1.npz"))) as data:
            fields = dict(data)
    del fields["point.post_relative_velocity_m_s"]
    payload = BytesIO()
    np.savez(payload, **fields)
    with pytest.raises(ValueError, match="inconsistent solve"):
        decode(payload.getvalue(), header, 1)


def test_reject_different_replay_pressure(tmp_path, monkeypatch):
    _record(tmp_path, monkeypatch)

    def different_drive(session, obs, start, *, core_count):
        return np.zeros((1, core_count), dtype=np.float32)

    monkeypatch.setattr(_PairSession, "render_core", different_drive)
    with pytest.raises(ValueError, match="pressure replay mismatch"):
        replay(tmp_path / ARCHIVE, 3)


@pytest.mark.parametrize("field", ["force", "rigid_contact_count"])
def test_missing_contact_inputs_fail_only_in_preview(field):
    env, _, contacts = _preview()
    observer = env._contact_audio_observer
    setattr(contacts, field, None)
    with pytest.raises(RuntimeError, match="contact evidence"):
        observer.sample(0.0)
    observer.strict = False
    observer.sample(0.0)


@pytest.mark.parametrize("field", ["pre_step", "com"])
def test_preview_requires_motion(field):
    env, *_ = _preview()
    observer = env._contact_audio_observer
    setattr(observer, field, None)
    with pytest.raises(RuntimeError, match="motion or COM"):
        observer.sample(0.0)


def test_explicit_zero_count_needs_no_contact_buffers():
    env, _, contacts = _preview()
    observer = env._contact_audio_observer
    contacts.rigid_contact_count[:] = 0
    contacts.force = None
    observer.sample(0.01, world=0)
    assert observer.drain() == ([], 0.0)


def _frame(path):
    with ZipFile(path) as archive:
        header = json.loads(archive.read("manifest.json"))
        with np.load(BytesIO(archive.read("1.npz"))) as data:
            return header, dict(data)


@pytest.mark.parametrize(("name", "match"), [
    ("sequence_id", "capture count"),
    ("point.captured_counts", "point counts"),
    ("point.shape0", "inconsistent solve evidence"),
    ("substep_time_s", "clock"),
    ("strike.0.time_s", "impact clock"),
    ("strike.0.rigid_contact_count", "impact count"),
])
def test_reject_corrupt_increment(tmp_path, monkeypatch, name, match):
    _record(tmp_path, monkeypatch)
    header, fields = _frame(tmp_path / ARCHIVE)
    fields[name] += 10
    payload = BytesIO()
    np.savez(payload, **fields)
    with pytest.raises(ValueError, match=match):
        decode(payload.getvalue(), header, 1)


def test_impact_recomputed_from_pre_step_motion(tmp_path, monkeypatch):
    from sensetwin.envs.sim2real_bench.audio_strike_evidence import (
        fresh_observer, reconstruct,
    )
    _record(tmp_path, monkeypatch)
    with ZipFile(tmp_path / ARCHIVE) as archive:
        header = json.loads(archive.read("manifest.json"))
        observer = fresh_observer(SimpleNamespace(**header))
        first = decode(archive.read("0.npz"), header, 0)
        assert not reconstruct(observer, first)
        second = decode(archive.read("1.npz"), header, 1)
    second.samples[0][1][1][0, 0] = 2.0
    with pytest.raises(ValueError, match="strike replay mismatch"):
        reconstruct(observer, second)


@pytest.mark.parametrize("torque", [0., 1.])
def test_proximity_with_verified_load(tmp_path, monkeypatch, torque):
    from sensetwin.sensors.audio.automatic_contact_solve import seal

    cursor, batches = _batches(tmp_path, monkeypatch)
    cursor.bind(batches[0])
    batch = batches[1]
    data = batch.contact_points
    _same_pair(batch, data)
    data["torque_on_body0_contact_nm"][1, 0] = torque
    data["solve_sequence"][0] = batch.capture_sequence - 1
    seal(data)
    step = cursor.bind(batch).clock[2]
    assert len(step.points) == 2
    if torque:
        assert not step.coupled_solves
        assert cursor.index == 2
        return
    solve, = step.coupled_solves
    assert solve.points == step.points[:1]
    assert not step.points[1].participates
    assert cursor.index == 2


def _same_pair(batch, data):
    for name in ("world", "shape0", "shape1", "body0", "body1"):
        data[name][1] = data[name][0]
    first = batch.arrays["world"] == 0
    for name in batch.arrays:
        batch.arrays[name] = batch.arrays[name][first]
