"""Contact-driver export, acoustic profiles and diagnostic rendering."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Material acoustic modal signatures: (fundamental_hz_list, decay, brightness).
MATERIAL_PROFILES: dict[str, tuple[tuple[float, ...], float, float]] = {
    "ceramic_2": ((1450.0, 2980.0, 5200.0, 7800.0), 14.0, 1.0),
    "glass_2": ((1820.0, 3650.0, 6100.0, 9200.0), 10.0, 1.15),
    "metal_2": ((920.0, 2150.0, 4420.0, 7100.0), 8.5, 1.10),
    "metal_steel_2": ((980.0, 2340.0, 4680.0, 7600.0), 8.0, 1.15),
    "wood_2": ((420.0, 890.0, 1680.0, 3100.0), 22.0, 0.72),
    "plastic_hard_2": ((640.0, 1420.0, 2850.0, 4900.0), 26.0, 0.85),
    "rubber_2": ((180.0, 390.0, 760.0, 1350.0), 35.0, 0.45),
    "cardboard_2": ((260.0, 580.0, 1220.0, 2400.0), 30.0, 0.55),
}

@dataclass
class AudioSensorData:
    """Latest causal acoustic observation tensors."""

    mel_patch: np.ndarray | None = None
    force_n: np.ndarray | None = None
    speed_m_s: np.ndarray | None = None
    impulse_j: np.ndarray | None = None
    activity: np.ndarray | None = None


def material_spectrum(
    freqs: np.ndarray, material: str
) -> tuple[np.ndarray, float]:
    """Return the unchanged material spectrum and modal decay."""
    modes, decay, bright = MATERIAL_PROFILES.get(
        str(material), MATERIAL_PROFILES["plastic_hard_2"]
    )
    spec = np.full_like(freqs, 0.04, dtype=np.float32)
    for k, f0 in enumerate(modes):
        bw = max(90.0, f0 * 0.18)
        amp = (1.0 / (1.0 + 0.35 * k)) * bright
        spec += amp * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
    spec /= max(float(spec.max()), 1e-6)
    return spec, float(decay)


def mel_center_freqs(
    n_mels: int, fmin: float = 60.0, fmax: float = 16000.0
) -> np.ndarray:
    """Return the unchanged online Log-Mel centre frequencies."""
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    mels = np.linspace(m_min, m_max, int(n_mels), dtype=np.float32)
    return (700.0 * (10.0 ** (mels / 2595.0) - 1.0)).astype(np.float32)


def reset_sensor_traces(sensor: Any) -> None:
    """Clear per-environment contact and microphone episode traces."""
    sensor._prev_time = -1.0
    _fill(sensor._prev_force, 0.0)
    _fill(sensor._energy_env, 0.0)
    _fill(sensor._mel_ring, -8.0)
    sensor._traces = [
        empty_audio_trace() for _ in range(int(sensor._num_envs))
    ]


def _fill(value: Any, fill: float) -> None:
    if value is not None:
        value.fill(fill)


def empty_audio_trace() -> dict[str, list[Any]]:
    """Return one empty aligned contact/microphone trace."""
    return {
        "times": [], "force_n": [], "speed_m_s": [],
        "activity": [], "fill_fraction": [], "impulse_times": [],
        "impulse_energy_j": [], "mic_pose": [],
    }


def record_trace(
    sensor: Any,
    index: int,
    time_s: float,
    force: np.ndarray,
    speed: np.ndarray,
    activity: np.ndarray,
    fill: np.ndarray,
    impulse_mask: np.ndarray,
    impulse_energy: np.ndarray,
    pose: np.ndarray,
) -> None:
    """Append aligned contact and microphone samples for one environment."""
    trace = sensor._traces[index]
    trace["times"].append(float(time_s))
    trace["force_n"].append(float(force[index]))
    trace["speed_m_s"].append(float(speed[index]))
    trace["activity"].append(float(activity[index]))
    trace["fill_fraction"].append(float(fill[index]))
    trace["mic_pose"].append(pose[index].tolist())
    if bool(impulse_mask[index]):
        trace["impulse_times"].append(float(time_s))
        trace["impulse_energy_j"].append(float(impulse_energy[index]))


def save_contact_driver(
    sensor: Any,
    path: str | Path,
    *,
    env: int = 0,
    task_id: str = "osl_lab_real2sim",
    duration_s: float | None = None,
) -> Path:
    """Write WorldSonus telemetry with aligned microphone-pose samples."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tr = sensor._traces[int(env)]
    times = _relative_times(tr)
    duration = duration_s
    if duration is None:
        duration = max(float(times[-1]) + 1.0 / 30.0, 0.2)
    meta = {
        "task_id": str(task_id),
        "material": str(sensor.cfg.audio_material),
        "mechanism": str(sensor.cfg.audio_mechanism),
        "prompt": str(sensor.cfg.audio_prompt),
        "sample_rate": int(sensor.cfg.sample_rate),
        "mass_kg": 0.22,
        "damping_scale": 1.0,
    }
    poses = np.asarray(
        tr.get("mic_pose") or [sensor.pose_w()[int(env)]], dtype=np.float64
    )
    np.savez_compressed(
        p,
        times=times,
        force_n=np.asarray(tr["force_n"] or [0.0], dtype=np.float64),
        speed_m_s=np.asarray(tr["speed_m_s"] or [0.0], dtype=np.float64),
        activity=np.asarray(tr["activity"] or [0.0], dtype=np.float64),
        fill_fraction=np.asarray(
            tr["fill_fraction"] or [0.0], dtype=np.float64
        ),
        impulse_times=_impulse_times(tr),
        impulse_energy_j=np.asarray(tr["impulse_energy_j"], dtype=np.float64),
        duration_s=np.array([float(duration)], dtype=np.float64),
        audio_meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        mic_id=np.array(str(sensor.cfg.name)),
        mic_pose=poses,
        mic_bind=np.array(str(sensor.cfg.bind)),
        mic_local_pose=np.array((*sensor.cfg.pos, *sensor.cfg.rot)),
    )
    return p


def _relative_times(trace: dict[str, list[float]]) -> np.ndarray:
    times = np.asarray(trace["times"], dtype=np.float64)
    if times.size == 0:
        return np.array([0.0], dtype=np.float64)
    return times - float(times[0])


def _impulse_times(trace: dict[str, list[float]]) -> np.ndarray:
    impulses = np.asarray(trace["impulse_times"], dtype=np.float64)
    if impulses.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return impulses - float(np.asarray(trace["times"])[0])


def render_audio_diagnostic(
    times: np.ndarray,
    force_n: np.ndarray,
    mel_history: np.ndarray,
    *,
    wav_mono: np.ndarray | None = None,
    sample_rate: int = 48000,
    title: str = "Contact Force + Causal Audio / WorldSonus 48 kHz",
    out_path: str | Path | None = None,
) -> np.ndarray:
    """Render contact force, optional waveform and Log-Mel diagnostics."""
    from PIL import Image, ImageDraw
    from sensetwin.sensors.tactile.tactile_viz import turbo_depth_rgb

    w, h = 920, 420
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 30], fill=(236, 240, 246))
    draw.text((12, 8), title, fill=(22, 32, 48))
    x0, x1 = 48, w - 20
    _force_panel(draw, times, force_n, x0, x1, 44, 176)
    if wav_mono is not None and len(wav_mono) > 100:
        wy0, wy1 = 190, 278
        _wave_panel(draw, wav_mono, x0, x1, wy0, wy1)
        my0, my1 = 290, h - 16
    else:
        my0, my1 = 192, h - 16
    _mel_panel(draw, mel_history, x0, x1, my0, my1, turbo_depth_rgb, img)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
    return np.asarray(img, dtype=np.uint8)


def _force_panel(draw: Any, times: Any, force: Any, x0: int, x1: int,
                 y0: int, y1: int) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255),
                   outline=(200, 210, 224))
    values = np.asarray(force, dtype=np.float32)
    if len(values) < 2:
        return
    peak = max(float(values.max()), 1.0)
    points = []
    for index, value in enumerate(values):
        px = x0 + int((x1 - x0) * index / max(len(values) - 1, 1))
        py = y1 - 8 - int((y1 - y0 - 16) * (value / peak))
        points.append((px, py))
    draw.line(points, fill=(37, 99, 235), width=2)
    label = f"Newton Contact Force (peak={float(values.max()):.2f} N)"
    draw.text((x0 + 8, y0 + 6), label, fill=(37, 99, 235))


def _wave_panel(draw: Any, wav: Any, x0: int, x1: int,
                y0: int, y1: int) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255),
                   outline=(200, 210, 224))
    mid = (y0 + y1) // 2
    bins = x1 - x0
    step = max(1, len(wav) // bins)
    peak = max(float(np.abs(wav).max()), 1e-4)
    for bx in range(bins):
        segment = wav[bx * step:(bx + 1) * step]
        if segment.size == 0:
            continue
        scale = (y1 - y0 - 10) * 0.5 / peak
        hi = int(float(segment.max()) * scale)
        lo = int(float(segment.min()) * scale)
        draw.line([(x0 + bx, mid - hi), (x0 + bx, mid - lo)],
                  fill=(16, 185, 129), width=1)
    rms = float(np.sqrt(np.mean(np.asarray(wav) ** 2)))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    label = (
        f"WorldSonus 48 kHz Waveform (peak={peak:.2f}, "
        f"rms={rms_db:.1f} dBFS)"
    )
    draw.text((x0 + 8, y0 + 6), label, fill=(5, 150, 105))


def _mel_panel(draw: Any, mel: Any, x0: int, x1: int, y0: int, y1: int,
               colour: Any, img: Any) -> None:
    from PIL import Image

    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim != 2 or mel.size == 0:
        return
    norm = np.clip((mel + 8.0) / 8.0, 0.0, 1.0)[::-1]
    spec = Image.fromarray(colour(norm)).resize(
        (x1 - x0, y1 - y0), Image.Resampling.BILINEAR
    )
    img.paste(spec, (x0, y0))
    draw.rectangle([x0, y0, x1, y1], outline=(200, 210, 224))
    label = f"Log-Mel Spectrogram ({mel.shape[0]} mels x {mel.shape[1]} frames)"
    draw.text((x0 + 8, y0 + 6), label, fill=(255, 255, 255))
