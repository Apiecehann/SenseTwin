"""A05 preview metrics and a single gain for audition."""

import json
from io import BytesIO

import numpy as np
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench.strict_recording import require

SR = 48000


def active_rms(signal):
    frames = np.mean(signal.reshape(-1, 960)**2, axis=1)
    return np.sqrt(np.mean(frames[frames > frames.max() * 1e-4]))


def bands(signal):
    power = np.abs(np.fft.rfft(signal, axis=-1))**2
    hz = np.fft.rfftfreq(signal.shape[-1], 1 / SR)
    total = power.sum()
    return dict(
        peak_hz=hz[np.argmax(power.sum(axis=0))],
        sub400_fraction=power[:, hz < 400].sum() / total,
        above2k_fraction=power[:, hz >= 2000].sum() / total,
        centroid_hz=(power @ hz).sum() / total,
        rms_pa=np.sqrt(np.mean(signal**2)),
    )


def windows(signal, starts, offset):
    chunks = np.stack([signal[i:i + 4800] for i in starts + offset])
    return bands(chunks * np.hanning(4800))


def describe(signal, starts):
    return dict(
        episode=bands(signal[None, :]),
        attack=windows(signal, starts, 0),
        tail=windows(signal, starts, 9600),
    )


def balance(block, report=None):
    audit = report or block.audit()
    return (
        audit.contact_j, audit.actuator_j, audit.dissipated_j,
        block.closing.radiated_j, audit.closing_j,
    )


def energy(rows, *, initial=(0., 0.)):
    """Summarize work relative to the initial radiation and storage."""
    pick, tune, heat, emitted, stored = rows.T
    require(np.isfinite(rows).all(), "nonfinite solve")
    radiated = emitted - initial[0]
    residual = np.cumsum(pick + tune - heat) - radiated - (stored - initial[1])
    error = np.abs(residual).max()
    passive = min(heat.min(), np.diff(radiated, prepend=0).min()) >= 0
    return dict(
        max_abs_energy_residual_j=error, pick_work_j=pick.sum(),
        shaft_work_j=tune.sum(), radiated_j=radiated[-1],
        cumulative_balance_ok=bool(passive and error < 1e-10),
    )


def audition(path, signal):
    gain = min(0.8 / np.abs(signal).max(), 10**(-26 / 20) / active_rms(signal))
    samples = (signal * gain).astype(np.float32)
    wavfile.write(path, SR, samples)
    rate, decoded = wavfile.read(path)
    require(rate == SR, "wrong rate")
    np.testing.assert_array_equal(decoded, samples)
    return dict(
        wav_gain_per_pa=gain,
        peak_fs=float(np.abs(samples).max()),
        active_rms_dbfs=float(20 * np.log10(active_rms(samples))),
        activity="20 ms frames within 40 dB of loudest frame RMS",
    )


def onsets(recording):
    with np.load(BytesIO(recording.payload)) as model:
        distance = np.linalg.norm(model["tips_m"], axis=1)
        close = distance < model["pick.radius_m"].item()
    return np.flatnonzero(np.diff(close.astype(int), prepend=0) == 1)


def compare(output, pressure, recording, info, rows):
    signal = recording.pressure.ravel()
    starts = onsets(recording)
    metrics = dict(
        diagnostic_only=True, tuning_success=info["tuning_success"],
        max_button_overlap_m=info["max_button_overlap_m"],
        source_digest=info["digest"], digest=recording.digest,
        samples=len(signal), reference=recording.reference,
        strict_audio_verified=True,
        stroke_samples=starts.tolist(),
        windows="100 ms Hann at stroke start and 200 ms later",
        v1=describe(pressure, starts), v2=describe(signal, starts),
        **energy(rows), **audition(output / "listening.wav", signal),
    )
    (output / "diagnostic.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf8"
    )
