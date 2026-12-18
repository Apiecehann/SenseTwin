"""Condition the existing WorldSonus dubber on the actual simulated plucks."""

import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from . import dub_worldsonus as ws


def string_reference(directory, gains, bank):
    metrics = json.loads((directory / "metrics.json").read_text())
    events = metrics["metrics"]["plucks"]
    if not events:
        raise ValueError("No measured string plucks in this episode")
    duration = float(metrics["duration_s"])
    samples = round(duration * ws.SR)
    chunks = math.ceil(samples / 4800)
    wave = np.zeros(chunks * 4800)
    for event in events:
        first = round(event["time_s"] * ws.SR)
        length = min(round(2.5 * ws.SR), samples - first)
        t = np.arange(length) / ws.SR
        tone = np.zeros(length)
        # Triangular string displacement at the soundhole, 104 mm from the saddle.
        for mode in range(1, 25):
            frequency = event["f0_hz"] * mode
            amplitude = math.sin(math.pi * mode * 0.104 / 0.337) / mode**2
            tone += amplitude * np.sin(2 * math.pi * frequency * t) * np.exp(-(2.8 + 0.38 * mode) * t)
        wave[first : first + length] += (1 - np.exp(-1100 * t)) * tone
    wave *= 0.65 / max(1.0e-12, abs(wave).max())
    stereo = np.repeat(wave[None, :], 2, axis=0).astype(np.float32)
    sf.write(directory / "physical.wav", stereo[:, :samples].T, ws.SR, subtype="FLOAT")
    extractor = ws.StreamingPeakControls()
    controls = torch.cat(
        [extractor(torch.from_numpy(stereo[:, k : k + 4800])) for k in range(0, len(wave), 4800)]
    )
    torch.save(
        {
            "controls": controls,
            "peaks_available": torch.ones(controls.shape[:2], dtype=torch.bool),
            "valid_samples": samples,
        },
        directory / "controls.pt",
    )
    return dict(
        task_id=metrics["task_id"],
        prompt=metrics["audio_meta"]["prompt"],
        material="wood_hard_1",
        mechanism="plucked_string",
        n_chunks=chunks,
        valid_samples=samples,
        duration_s=duration,
        physical_peak=float(abs(wave).max()),
        physical_rms_dbfs=float(20 * np.log10(np.sqrt(np.mean(wave[:samples] ** 2)))),
        plucks=events,
    )


def mix_string(directory):
    """Keep the measured fundamental audible over the generated instrument response."""
    import subprocess
    from scipy.signal import windows

    rendered, sr = sf.read(directory / "rendered.wav", always_2d=True)
    physical, psr = sf.read(directory / "physical.wav", always_2d=True)
    if sr != 48000 or psr != sr or physical.shape != rendered.shape:
        raise ValueError("Mismatched physical and WorldSonus stems")
    metrics = json.loads((directory / "metrics.json").read_text())
    plucks = metrics["metrics"]["plucks"]
    time = np.arange(len(rendered)) / sr
    active = np.zeros(len(rendered))
    for event in plucks:
        delta = time - event["time_s"]
        active = np.maximum(active, np.where(delta >= 0, np.exp(-1.4 * np.maximum(delta, 0)), 0.0))
    mix = 0.92 * physical + rendered * (0.65 - 0.44 * active[:, None])
    mix *= min(1.0, 0.93 / max(1.0e-12, np.abs(mix).max()))
    path = directory / "string_with_worldsonus.wav"
    sf.write(path, mix, sr, subtype="FLOAT")
    movie = directory / "video_dubbed.mp4"
    ws.mux_mp4(directory / "video_silent.mp4", path, movie, float(metrics["duration_s"]))
    decoded = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(movie), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    )
    track = np.frombuffer(decoded, dtype="<f4")
    measured = []
    nfft = sr * 4
    for event in plucks:
        start = round((event["time_s"] + 0.02) * sr)
        y = track[start : start + round(0.40 * sr)]
        spectrum = np.abs(np.fft.rfft(y * windows.hann(len(y)), nfft))
        band = spectrum[round(340 * nfft / sr) : round(530 * nfft / sr)]
        estimate = (int(np.argmax(band)) + round(340 * nfft / sr)) * sr / nfft
        if abs(estimate - event["f0_hz"]) > 1.5:
            raise ValueError(f"Encoded string fundamental mismatch at {event['time_s']} s: {estimate} Hz")
        measured.append(estimate)
    report_path = directory / "audio_report.json"
    report = json.loads(report_path.read_text())
    report["delivery_mix"] = {
        "stems": ["WorldSonus rendered.wav", "physical modal string"],
        "measured_pluck_hz": [p["f0_hz"] for p in plucks],
        "aac_pluck_hz": measured,
        "physical_stem_gain": 0.92,
        "audio_peak": float(abs(mix).max()),
        "audio_rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(mix * mix)))),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Verified encoded plucks (Hz)", measured, flush=True)


if __name__ == "__main__":
    only = "--mix-only" in sys.argv[1:]
    dirs = [Path(p) for p in sys.argv[1:] if p != "--mix-only"]
    if not only:
        # Substitute just the physical reference in this isolated dubber process.
        with patch.object(ws, "build_physical_reference", string_reference):
            ws.dub_tasks(dirs)
    for directory in dirs:
        mix_string(directory)
