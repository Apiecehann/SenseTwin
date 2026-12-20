"""Measure and audition matched A05 plucks in their original sample order."""

import json

import numpy as np
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench.strict_recording import WIDTH, require

from .compare_a05 import SR
from .pitch_a05 import fundamental

# Same fixed propagation time as the seed 42 audit.
DELAY = 77
LEAD = SR // 20
LENGTH = SR * 3 // 2


def excerpts(samples, pairs):
    starts = pairs[:, 0] + DELAY - LEAD
    notes = np.stack([samples[i:i + LENGTH] for i in starts])
    ramp = np.sin(np.linspace(0, np.pi / 2, SR // 40)) ** 2
    notes[:, :len(ramp)] *= ramp
    notes[:, -len(ramp):] *= ramp[::-1]
    return notes.ravel()


def write(path, samples):
    require(np.max(np.abs(samples)) < 1, "clipping")
    wavfile.write(path, SR, samples)
    rate, signal = wavfile.read(path)
    require(rate == SR, "unexpected sample rate")
    np.testing.assert_array_equal(signal, samples)
    return signal


def stroke(samples, pair, target):
    release = (int(pair[1]) + DELAY) / SR
    hz = fundamental(samples, SR, release)
    return dict(
        release_s=release, hz=hz, cents=1200 * np.log2(hz / target)
    )


def plucks(samples, pairs, rows, target):
    strokes = []
    for start, end in pairs:
        first = start // WIDTH
        stop = end // WIDTH + 1
        work = rows[first:stop, 0].sum()
        require(work > 0, "missing pluck")
        note = stroke(samples, (start, end), target)
        strokes.append(dict(note, pick_work_j=work))
    cents = np.array([note["cents"] for note in strokes])
    require(np.all(np.diff(cents) > 25), "insufficient pitch steps")
    require(abs(cents[-1]) < 2, "missed acoustic target")
    return strokes


def publish(output, original, wide, pairs, rows, info):
    output.mkdir(parents=True, exist_ok=True)
    peak = max(np.abs(original).max(), np.abs(wide).max())
    gain = 0.8 / peak
    before = (original * gain).astype(np.float32)
    after = write(output / "prescribed.wav", (wide * gain).astype(np.float32))
    comparison = np.concatenate([
        excerpts(before, pairs), np.zeros(SR // 2, dtype=np.float32),
        excerpts(after, pairs),
    ])
    write(output / "comparison.wav", comparison)
    target = info["target_hz"]
    info.update(
        experiment="Prescribed tightening only. No robot motion evidence.",
        comparison="Original then prescribed, 1.5 s each, 0.5 s group gap",
        samples=len(wide), sample_rate=SR, wav_gain_per_pa=gain,
        original=[stroke(before, pair, target) for pair in pairs],
        prescribed=plucks(after, pairs, rows, target),
    )
    report = json.dumps(info, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report + "\n", encoding="utf8")
    print(report)
