"""Export A04 pressure from the online preview or verified replay."""

from hashlib import sha256
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from sensetwin.sensors.audio.automatic_contact_points import MOTION

from .audio_archive import ARCHIVE, graph_inputs
from .audio_increment import activity, decode
from .audio_publication import checked, exact, manifest_digest, require
from .audio_binding import BenchBinding
from .audio_strike_evidence import fresh_observer, reconstruct
from .audio_preview import BenchSession, MIC, SR
from .audio_solver import drive, enabled
from .run_hang_mug import _gain, _write


def _manifest(archive, frames):
    if frames <= 0:
        raise ValueError("empty A04 preview")
    if "manifest.json" not in archive.namelist():
        raise ValueError("missing A04 manifest, recapture required")
    header = json.loads(archive.read("manifest.json"))
    _check_settings(header)
    _coverage(archive, frames, header)
    specs = header["specs"]
    order = header["pair_order"]
    require(sorted(specs) == sorted(order), "invalid A04 pair order")
    header["specs"] = {name: specs[name] for name in order}
    return SimpleNamespace(**header)


def _coverage(archive, frames, header):
    expected = ["manifest.json"] + [f"{i}.npz" for i in range(frames)]
    if frames != header["frames"]:
        raise ValueError("A04 video and audio frame count mismatch")
    if sorted(archive.namelist()) != sorted(expected):
        raise ValueError("incomplete A04 evidence, recapture required")


def _check_settings(header):
    from .aud04_assets import TASK_ID

    require(header["version"] == 3, "unsupported A04 archive")
    require(header["task"] == TASK_ID, "incompatible A04 task")
    require(header["sample_rate"] == SR, "unsupported A04 sample rate")
    require(tuple(header["listener"]) == MIC, "incompatible A04 listener")
    require(header["duration"] == 1 / 30, "incompatible A04 clock")
    require(header["solver_clock"] is True, "missing A04 solver clock")
    require(header["solver_drive"] is True, "missing A04 solver drive")
    for key, value in graph_inputs().items():
        require(header[key] == value, f"incompatible A04 {key}")
    required = {
        "episode_seed", "specs", "pair_order", "origin", "colliders",
        "mass_kg", "material", "observer_model", "mic", "mel_shape",
        "advances", "substeps", "frames", "hashes", "cumulative",
    }
    missing = sorted(required.difference(header))
    require(not missing, f"missing A04 evidence {missing}")
    digest = header.pop("digest")
    require(manifest_digest(header) == digest, "A04 manifest mismatch")
    require(len(header["hashes"]) == header["frames"], "missing hashes")


class _Audit:
    """Keep signed mechanical work separate from received exposure."""

    def __init__(self):
        self.available = True
        self.faults = 0
        self.strikes = []
        self.work = np.zeros(3)

    def add(self, batch, impacts, available):
        self.available &= available
        if not set(MOTION).issubset(batch.contact_points):
            self.work = None
        for step in batch.binding.clock:
            self.faults += len(step.faults)
            ids = [p.ordinal for p in step.points
                   if p.owner is not None and p.world == 0]
            self._add_signed(batch.contact_points, step, ids)
        self.strikes.extend(dict(
            pair=e.pair_id, time_s=e.time_s, compression_j=e.energy_j)
            for e in impacts if e.source == "solver")

    def _add_signed(self, data, step, ids):
        if self.work is not None:
            self.work += _signed(data, step, ids)

    def report(self, audio):
        work = self.work if self.work is not None else (None,) * 3
        return dict(surface_evidence=self.available,
                    complete=self.available and not self.faults,
                    fault_rows=self.faults, strikes=self.strikes,
                    signed_normal_j=work[0], signed_slide_j=work[1],
                    signed_torque_j=work[2],
                    exposure_pa2_s=float(np.square(audio, dtype=float).sum()
                                         / SR))


def _signed(data, step, ids):
    if not ids:
        return np.zeros(3)
    f = data["force_on_body0_world_n"][ids].astype(float)
    t = data["torque_on_body0_contact_nm"][ids].astype(float)
    n = data["normal_a_to_b"][ids].astype(float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    v = _mean(data, ids, "relative_velocity_m_s")
    w = _mean(data, ids, "relative_angular_velocity_rad_s")
    axial = n * np.sum(f * n, axis=1, keepdims=True)
    work = np.array([np.sum(axial * v), np.sum((f - axial) * v),
                     np.sum(t * w)])
    return work * (step.end_s - step.start_s)


def _mean(data, ids, name):
    return .5 * (data[name][ids].astype(float) + data["post_" + name][ids])


def _render(session, meta, index, batch, observer, audit):
    start = batch.start
    dt = meta.duration / meta.substeps
    observer.friction[0].clear()
    episode = SimpleNamespace(context=SimpleNamespace(time_s=start))
    observer.events[0] = reconstruct(observer, batch)
    points = batch.contact_points
    drive(observer, [episode], batch.arrays, dt, points)
    impacts, _ = observer.drain()
    actual = activity(impacts, observer.friction[0])
    require(actual == batch.activity,
            f"A04 event or work replay mismatch at frame {index}")
    audit.add(batch, impacts, enabled(observer.specs, points))
    return session.render(
        meta, start, meta.duration, impacts, observer.friction[0])


@checked
def replay(path, frames, *, rigid_work='off'):
    """Rebuild pressure without using recorded output as a render input."""
    with ZipFile(path) as archive:
        meta = _manifest(archive, frames)
        session = BenchSession(*meta.mel_shape, audit=True)
        observer = fresh_observer(meta)
        cursor = BenchBinding(vars(meta), rigid_work)
        audit = _Audit()
        wave = []
        points = 0
        for index in range(frames):
            payload = archive.read(f"{index}.npz")
            require(sha256(payload).hexdigest() == meta.hashes[index],
                    f"A04 checksum mismatch at frame {index}")
            batch = decode(payload, vars(meta), index)
            batch.binding = cursor.bind(batch)
            points += sum(len(step.points) for step in batch.binding.clock)
            audio, patch = _render(session, meta, index, batch, observer,
                                   audit)
            exact("pressure", audio, batch.pressure, index)
            exact("Mel", patch, batch.patch, index)
            wave.append(audio)
    audio = np.concatenate(wave)
    graph = session.graph
    details = dict(
        modal_blocks=graph.source.blocks if graph is not None else None,
        source_audit=audit.report(audio),
        rigid_diagnostic=cursor.diagnostic(),
        frames=frames, sample_rate=SR, points=points,
        pressure_max_abs_error=0., mel_max_abs_error=0.,
        rtol=0., atol=0.,
    )
    return audio, details


def export_audio(output, frames, wave=None, *, rigid_work="off"):
    if wave is None:
        audio, details = replay(
            output / ARCHIVE, frames, rigid_work=rigid_work)
    else:
        audio, details = _online(wave, frames)
    tracks = dict(audio=audio)
    _write(output, tracks, details, _gain([(tracks, details)]), False)


def _online(wave, frames):
    if not frames or len(wave) != frames:
        raise ValueError("A04 video and audio frame count mismatch")
    audio = np.concatenate(wave)
    if audio.shape != (frames * (SR // 30),):
        raise ValueError("incomplete A04 pressure")
    return audio, dict(frames=frames, sample_rate=SR, source="online")
