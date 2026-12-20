"""Empirical 48 kHz listening replay from measured horizontal pair work."""

import hashlib
import json

import numpy as np
from scipy import signal
import soundfile as sf

from scripts.slide_capture import OUT, TASK

SR = 48000


def evidence(rows):
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite evidence")
    xy = rows[:, :2] - rows[:, 3:5]
    travel = np.diff(xy, axis=0)
    work = -(travel * rows[1:, 6:8]).sum(axis=1)
    if np.any(work < 0):
        raise ValueError("pair adds translational energy")
    return xy[:, 0], work


def grain(x):
    # Empirical surface roughness at 55 micron spacing, retraced on return.
    grid = np.arange(-0.14, 0.141, 55e-6)
    heights = np.random.default_rng(42).standard_normal(grid.size)
    return np.interp(x, grid, heights)


def excitation(x, work, dt):
    n = round(dt * SR)
    clock = np.arange(len(work) * n) / n
    position = np.interp(clock, np.arange(len(x)), x)
    kernel = np.hanning(round(0.028 * SR))
    power = np.repeat(work / dt, n)
    spread = np.convolve(power, kernel / kernel.sum())[:len(clock)]
    return grain(position) * np.sqrt(spread)


def resonance(source, frequency, quality):
    return signal.lfilter(*signal.iirpeak(frequency, quality, fs=SR),
                          source)


def render(rows, dt):
    x, work = evidence(rows)
    drive = excitation(x, work, dt)
    # Broad plate modes and a higher, less damped specimen response.
    sound = (resonance(drive, 355, 4) + resonance(drive, 720, 5)
             + 0.63 * resonance(drive, 1330, 6)
             + 0.32 * resonance(drive, 2440, 8))
    return sound, work


def report(rows, dt, work, pcm):
    return dict(
        task=TASK, diagnostic="empirical guided slide, no robot grasp",
        limitations="translation only, intermittent contact, uncalibrated",
        drive="angular velocity reset, horizontal impulse servo",
        solver="MJWarp, single substep, impratio 0.1, point contact",
        sample_rate_hz=SR, duration_s=len(pcm) / SR,
        first_position_time_s=dt, solver_hz=1 / dt,
        signed_dissipation_j=work.sum(), returned_j=-work[work < 0].sum(),
        load_duty=float(np.mean(rows[1:, 8] > 0)),
        peak_load_n=rows[1:, 8].max(), mean_load_n=rows[1:, 8].mean(),
        relative_travel_m=np.abs(np.diff(rows[:, 0] - rows[:, 3])).sum(),
        peak=np.max(abs(pcm)), rms=np.sqrt(np.mean(pcm**2)),
        work_by_quarter_j=[v.sum() for v in np.array_split(work, 4)],
    )


def main():
    path = OUT / "capture.npz"
    with np.load(path) as data:
        dt = float(data["dt"])
        rows = data["rows"]
        sound, work = render(rows, dt)
        peak = np.max(abs(sound))
        if not 0 < peak < np.inf:
            raise ValueError("expected audible finite sliding")
        gain = 0.68 / peak
        pcm = gain * sound
        metrics = report(rows, dt, work, pcm)
        metrics.update(gain=gain, device=str(data["device"]),
                       mu=float(data["mu"]),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sf.write(OUT / "audio.wav", pcm, SR, subtype="PCM_24")
    text = json.dumps(metrics, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
