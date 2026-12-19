"""Preserve A04 solved increments and the microphone read at each frame."""

from dataclasses import asdict
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from sensetwin.sensors.audio.automatic_contact_points import (
    require_lossless, validate_increment,
)
from sensetwin.sensors.audio.automatic_contact_runtime_substeps import (
    _bind_sequence,
)
from sensetwin.sensors.audio.automatic_contact_substep_io import (
    FIELD_ORDER, _validate_array,
)

from sensetwin.sensors.audio.automatic_contact_point_io import (
    check_pairs,
)
from .audio_binding import BenchBinding
from .audio_strike_evidence import model_inputs, pack, snapshot, unpack
from .audio_preview import MIC, SR

ARCHIVE = "bench_audio.zip"


def _header(env):
    observer = env._contact_audio_observer
    meta = env.task.audio_meta
    preview = env._preview_audio
    name, = env.cfg.sensors.audio_observe
    steps = env.cfg.sim.physics.num_substeps * env.cfg.decimation
    return dict(
        version=2, task=env.task.task_id, mic=name, listener=MIC,
        sample_rate=SR, mel_shape=preview.session.mel.patch.shape,
        mass_kg=meta.mass_kg, material=meta.material,
        observer_model=model_inputs(observer), advances=env.cfg.decimation,
        specs=observer.specs, substeps=steps,
        origin=preview.step * env.cfg.sim.dt,
        duration=env.cfg.sim.dt * env.cfg.decimation,
    )


def _encode(batch, pressure, patch):
    stream = BytesIO()
    np.savez(
        stream, pressure=pressure, patch=patch,
        sequence_id=batch.capture_sequence,
        strikes=json.dumps([asdict(row) for row in batch.impacts]),
        **batch.arrays, **batch.samples,
        **{"point." + k: v for k, v in batch.contact_points.items()},
    )
    return stream.getvalue()


def _clock(header, index, sequence):
    if sequence != header["substeps"]:
        raise ValueError("invalid Bench substep capture count")
    dt = header["duration"]
    return SimpleNamespace(
        sample_index=index, capture_sequence=sequence, dropped_samples=0,
        duration_s=dt, time_s=header["origin"] + (index + 1) * dt,
    )


def decode(payload, header, index):
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        fields = dict(data)
    batch = _clock(header, index, fields["sequence_id"].item())
    batch.contact_points = {
        k[6:]: v for k, v in fields.items() if k.startswith("point.")}
    validate_increment(
        batch, sample_index=index, start_s=batch.time_s - batch.duration_s,
        substeps=header["substeps"])
    batch.arrays = {name: fields[name] for name in FIELD_ORDER}
    _check_pairs(batch)
    batch.samples = tuple(unpack(fields, header, index))
    batch.impacts = json.loads(fields["strikes"].item())
    batch.pressure = fields["pressure"]
    batch.patch = fields["patch"]
    return batch


def _check_pairs(batch):
    rows = batch.arrays
    _validate_rows(rows)
    if np.any(rows["sample_index"] != batch.sample_index):
        raise ValueError("Bench pair sample mismatch")
    _check_sequence(batch)
    points = batch.contact_points
    _check_times(rows, points)
    _check_duration(points, batch.duration_s)
    if not np.array_equal(points.get("captured_counts"),
                          points["point_count"]):
        raise ValueError("Bench point counts disagree with capture")
    check_pairs(points, rows)


def _check_sequence(batch):
    if np.any(batch.arrays["sequence"] != batch.capture_sequence):
        raise ValueError("Bench pair capture sequence mismatch")


def _validate_rows(rows):
    count = len(rows["sequence"])
    for name, values in rows.items():
        _validate_array(name, values, count)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite Bench pair evidence")


def _check_duration(points, duration):
    dt = points["duration_s"]
    if not np.allclose(dt, duration / len(dt), atol=1e-10, rtol=0):
        raise ValueError("Bench solver timestep mismatch")


def _check_times(rows, points):
    idx = rows["substep_index"]
    if np.any(idx < 0) or np.any(idx >= len(points["duration_s"])):
        raise ValueError("invalid Bench pair substep")
    ends = points["substep_time_s"][idx]
    if not np.allclose(ends, rows["substep_time_s"], rtol=0, atol=1e-10):
        raise ValueError("Bench pair clock mismatch")


class AudioArchive:
    """Commit a bounded control interval only after the sensor read."""

    def __init__(self, env, output, outputs):
        self.header = _header(env)
        self.cursor = BenchBinding(self.header)
        self.samples = []
        env._contact_audio_observer.record = self.record
        self.file = outputs.enter_context(ZipFile(output / ARCHIVE, "w"))
        self.index = 0
        self.pending = None

    def record(self, time_s, motion, contacts):
        self.samples.append(snapshot(time_s, motion, contacts))

    @property
    def start_s(self):
        return self.header["origin"] + self.index * self.header["duration"]

    def capture(self, env, summary):
        if self.pending is not None or summary.substep_forces is None:
            raise RuntimeError("missing Bench read or solver evidence")
        batch = _clock(self.header, self.index, summary.last_sequence)
        if abs(summary.time_s - self.start_s - batch.duration_s) > 1e-10:
            raise ValueError("Bench capture clock mismatch")
        forces = summary.substep_forces
        batch.arrays = forces.arrays
        _check_sequence(batch)
        bound = _bind_sequence(
            forces, batch, None, self.index,
            self.header["substeps"])
        batch.contact_points = bound.contact_points
        _check_pairs(batch)
        batch.binding = self.cursor.bind(batch)
        batch.impacts = tuple(env._contact_audio_observer.events[0])
        batch.samples = pack(self.samples, self.header)
        self.samples.clear()
        self.pending = batch

    def write(self, pressure, sensed):
        name = self.header["mic"]
        patch = sensed[f"audio:{name}"]["values"][0, ..., 0]
        payload = _encode(self.pending, pressure, patch)
        recovered = decode(payload, self.header, self.index)
        require_lossless(self.pending, recovered)
        self.file.writestr(f"{self.index}.npz", payload)
        self.pending = None
        self.index += 1

    def finish(self):
        if self.pending is not None or not self.index:
            raise RuntimeError("incomplete A04 capture")
        header = dict(self.header, frames=self.index,
                      zero_response_failure=self.cursor.failure)
        self.file.writestr("manifest.json", json.dumps(header, default=sorted))


def finish(env):
    preview = getattr(env, "_preview_audio", None)
    archive = getattr(preview, "archive", None)
    if archive:
        archive.finish()
    return archive


def export(archive, output, state):
    if archive:
        from .audio_replay import export_audio
        export_audio(output, state.writer.frames)
        state.video = "showcase.mp4"


def start(env, output, outputs, headless):
    if headless:
        return
    from .aud04_assets import TASK_ID
    if getattr(env.task, "task_id", None) == TASK_ID:
        _attach(env, output, outputs)


def _attach(env, output, outputs):
    if getattr(env, "_preview_audio", None) is None:
        raise RuntimeError("A04 requires online microphone reads")
    env._preview_audio.archive = AudioArchive(env, output, outputs)
