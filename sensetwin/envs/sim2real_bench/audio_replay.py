"""Export A04 pressure from the online preview or verified replay."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from .audio_archive import ARCHIVE, decode
from .audio_binding import BenchBinding
from .audio_strike_evidence import fresh_observer, reconstruct
from .audio_preview import BenchSession, MIC, SR
from .audio_work import append_work
from .run_hang_mug import _gain, _write


def _manifest(archive, frames):
    if frames <= 0:
        raise ValueError("empty A04 preview")
    if "manifest.json" not in archive.namelist():
        raise ValueError("missing A04 manifest, recapture required")
    header = json.loads(archive.read("manifest.json"))
    _coverage(archive, frames, header)
    _check_settings(header)
    return SimpleNamespace(**header)


def _coverage(archive, frames, header):
    expected = ["manifest.json"] + [f"{i}.npz" for i in range(frames)]
    if frames != header["frames"]:
        raise ValueError("A04 video and audio frame count mismatch")
    if sorted(archive.namelist()) != sorted(expected):
        raise ValueError("incomplete A04 evidence, recapture required")


def _check_settings(header):
    if header["version"] != 2 or header["sample_rate"] != SR:
        raise ValueError("unsupported A04 archive, recapture required")
    if tuple(header["listener"]) != MIC or header["duration"] != 1 / 30:
        raise ValueError("incompatible A04 listener or clock")


def _error(name, value, reference):
    if value.shape != reference.shape or value.dtype != reference.dtype:
        raise ValueError(f"A04 {name} layout mismatch")
    if not np.allclose(value, reference, rtol=1e-5, atol=1e-7):
        raise ValueError(f"A04 {name} replay mismatch")
    return float(np.max(np.abs(value - reference)))


def _render(session, meta, index, batch, observer):
    start = index / 30
    dt = meta.duration / meta.substeps
    observer.friction[0].clear()
    episode = SimpleNamespace(context=SimpleNamespace(time_s=start))
    append_work(observer, [episode], batch.arrays, dt)
    impacts = reconstruct(observer, batch)
    return session.render(
        meta, start, meta.duration, impacts, observer.friction[0])


def replay(path, frames):
    """Rebuild pressure without using recorded output as a render input."""
    with ZipFile(path) as archive:
        meta = _manifest(archive, frames)
        session = BenchSession(*meta.mel_shape)
        observer = fresh_observer(meta)
        cursor = BenchBinding(vars(meta))
        wave = []
        pressure_error = mel_error = 0.0
        points = 0
        for index in range(frames):
            payload = archive.read(f"{index}.npz")
            batch = decode(payload, vars(meta), index)
            batch.binding = cursor.bind(batch)
            points += sum(len(step.points) for step in batch.binding.clock)
            audio, patch = _render(session, meta, index, batch, observer)
            error = _error("pressure", audio, batch.pressure)
            pressure_error = max(pressure_error, error)
            error = _error("Mel", patch, batch.patch)
            mel_error = max(mel_error, error)
            wave.append(audio)
    _verify_diagnostic(meta, cursor)
    details = dict(
        rigid_diagnostic=cursor.diagnostic(),
        zero_response_failure=cursor.failure,
        frames=frames, sample_rate=SR, points=points,
        pressure_max_abs_error=pressure_error, mel_max_abs_error=mel_error,
        rtol=1e-5, atol=1e-7,
    )
    return np.concatenate(wave), details


def _verify_diagnostic(meta, cursor):
    if getattr(meta, "rigid_diagnostic", None) != cursor.diagnostic():
        raise ValueError("Bench rigid diagnostic mismatch, recapture")
    if meta.zero_response_failure != cursor.failure:
        raise ValueError("Bench zero response diagnostic mismatch")


def export_audio(output, frames, wave=None):
    if wave is None:
        audio, details = replay(output / ARCHIVE, frames)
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
