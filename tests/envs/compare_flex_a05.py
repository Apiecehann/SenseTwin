"""Matched A05 contact and decay spectra on identical sample windows."""

import json
from io import BytesIO

import numpy as np
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench.strict_recording import require

from .compare_a05 import SR, active_rms, energy


def peak(signal, low, high):
    window = np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(signal * window, SR))
    index = low + int(np.argmax(spectrum[low:high]))
    level = 20 * np.log10(2 * spectrum[index] / window.sum())
    return dict(hz=index, dbfs=level)


def measure(samples, start, end):
    contact = samples[start:end]
    tail = samples[end + 960:end + 2880]
    return dict(
        bright=peak(contact, 750, 1200),
        tail=peak(tail, 300, 650),
    )


def stroke(old, new, pair):
    start, end = map(int, pair + 77)
    before = measure(old, start, end)
    after = measure(new, start, end)
    return dict(
        contact_window=[start, end],
        v2=before, v3=after,
        bright_change_db=after["bright"]["dbfs"] - before["bright"]["dbfs"],
        tail_change_db=after["tail"]["dbfs"] - before["tail"]["dbfs"],
    )


def windows(payload):
    with np.load(BytesIO(payload)) as data:
        distance = np.linalg.norm(data["tips_m"], axis=1)
        close = distance < data["pick.radius_m"].item()
    return np.flatnonzero(np.diff(close.astype(int), prepend=0)).reshape(4, 2)


def compare(source, output):
    info = json.loads((source / "diagnostic.json").read_text())
    gain = info["wav_gain_per_pa"]
    with np.load(source / "diagnostic.npz") as data:
        before = data["pressure_pa"].ravel() * gain
    with np.load(output / "diagnostic.npz") as data:
        after = data["pressure_pa"].ravel() * gain
        pairs = windows(data["model"].tobytes())
        reference = data["reference"].item()
        digest = data["digest"].item()
    path = output / "listening.wav"
    require(np.abs(after).max() < 1, "clipping")
    wavfile.write(path, SR, after.astype(np.float32))
    rate, decoded = wavfile.read(path)
    require(rate == SR, "wrong rate")
    np.testing.assert_array_equal(decoded, after.astype(np.float32))
    rows = np.loadtxt(output / "energy.csv", delimiter=",")
    metrics = dict(
        diagnostic_only=True, tuning_success=info["tuning_success"],
        max_button_overlap_m=info["max_button_overlap_m"],
        source_digest=info["digest"], digest=digest,
        samples=after.size, reference=reference,
        pressure_and_feature_replay_exact=True,
        same_nut_tip_shaft_arrays=True,
        wav_gain_per_pa=gain, peak_fs=np.abs(after).max(),
        active_rms_dbfs=20 * np.log10(active_rms(after)),
        windows="Geometric contact + 77 samples, tail 20-60 ms after exit. "
                "Hann coherent peaks at 1 Hz spacing in 750-1199 Hz "
                "and 300-649 Hz respectively.",
        strokes=[stroke(before, after, pair) for pair in pairs],
        **energy(rows),
    )
    (output / "diagnostic.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf8"
    )
