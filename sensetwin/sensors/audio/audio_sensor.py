"""Contact-driven Audio Sensor (`kind: audio`) for Observation-Scaling-Law & WorldSonus 48 kHz.

Provides BOTH:
  1. **Online causal acoustic observations** (`(E, n_mels, n_frames)` float32 Log-Mel spectrogram patch)
     synthesized causally at each control step from live Newton contact force, impact transients,
     and sliding velocity using material-specific modal frequency profiles (< 0.4 ms CPU, zero latency
     for real-time closed-loop multimodal policies).
  2. **Exact WorldSonus `step=256000` 48 kHz physics driver export** (`contact_driver.npz`), recording
     the full episode's `times`, `force_n`, `speed_m_s`, `activity`, `fill_fraction`, `impulse_times`,
     `impulse_energy_j`, and `audio_meta_json` so `tools/worldsonus_dub.py` can render true 48 kHz
     Video+Text+Physics neural audio and mux it with zero manual glue code.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sensetwin.sim.backends import SensorBaseCfg, configclass, resolve_symbol
from sensetwin.sensors.audio.contact_trace import ContactTrace
from sensetwin.sensors.kinds import AUDIO_FIELDS, ROLE_OBSERVE, ROLE_RECORD, SensorCfg, SensorKind

__all__ = [
    "AUDIO_ENTITY_PREFIX",
    "AUDIO_FIELDS",
    "AUDIO_KIND",
    "AudioKind",
    "AudioSensor",
    "AudioSensorCfg",
    "AudioSensorData",
    "audio_entity_name",
    "render_audio_diagnostic",
]

AUDIO_ENTITY_PREFIX: str = "audio_"

# Material acoustic modal signatures: (fundamental_hz_list, decay_rate, brightness)
_MATERIAL_PROFILES: dict[str, tuple[tuple[float, ...], float, float]] = {
    "ceramic_2": ((1450.0, 2980.0, 5200.0, 7800.0), 14.0, 1.0),
    "glass_2": ((1820.0, 3650.0, 6100.0, 9200.0), 10.0, 1.15),
    "metal_2": ((920.0, 2150.0, 4420.0, 7100.0), 8.5, 1.10),
    "metal_steel_2": ((980.0, 2340.0, 4680.0, 7600.0), 8.0, 1.15),
    "wood_2": ((420.0, 890.0, 1680.0, 3100.0), 22.0, 0.72),
    "plastic_hard_2": ((640.0, 1420.0, 2850.0, 4900.0), 26.0, 0.85),
    "rubber_2": ((180.0, 390.0, 760.0, 1350.0), 35.0, 0.45),
    "cardboard_2": ((260.0, 580.0, 1220.0, 2400.0), 30.0, 0.55),
}


def audio_entity_name(name: str) -> str:
    text = str(name)
    if not text.isidentifier():
        raise ValueError(
            f"{text!r} is not an audio sensor name: use letters, digits, and underscores "
            f"(becomes scene entity audio_{text})"
        )
    return f"{AUDIO_ENTITY_PREFIX}{text}"


def _mel_center_freqs(n_mels: int, fmin: float = 60.0, fmax: float = 16000.0) -> np.ndarray:
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    mels = np.linspace(m_min, m_max, int(n_mels), dtype=np.float32)
    return (700.0 * (10.0 ** (mels / 2595.0) - 1.0)).astype(np.float32)


@dataclass
class AudioSensorData:
    """Latest causal acoustic observation tensors."""

    mel_patch: np.ndarray | None = None   # (E, n_mels, n_frames) float32 normalized Log-Mel [-8..0]
    force_n: np.ndarray | None = None     # (E,) float32
    speed_m_s: np.ndarray | None = None   # (E,) float32
    impulse_j: np.ndarray | None = None   # (E,) float32
    activity: np.ndarray | None = None    # (E,) float32 [0..1]


@configclass
class AudioSensorCfg(SensorBaseCfg):
    """Configuration for an OSL contact-physics & WorldSonus audio sensor."""

    class_type: type | str = "sensetwin.sensors.audio.audio_sensor:AudioSensor"

    name: str = "mic"
    audio_material: str = "plastic_hard_2"
    audio_mechanism: str = "impact"
    audio_prompt: str = "A robotic arm manipulates objects on a matte laboratory workbench."
    sample_rate: int = 48000
    n_mels: int = 64
    n_frames: int = 16
    impulse_force_threshold_n: float = 0.65
    update_period: float = 0.0


class AudioSensor(resolve_symbol("SensorBase")[0]):
    """Causal contact-physics audio sensor producing live Log-Mel patches + WorldSonus drivers."""

    cfg: AudioSensorCfg

    def __init__(self, cfg: AudioSensorCfg):
        self._data = AudioSensorData()
        self._mel_freqs: np.ndarray = _mel_center_freqs(int(cfg.n_mels))
        self._prev_force: np.ndarray | None = None
        self._prev_time: float = -1.0
        self._mel_ring: np.ndarray | None = None
        self._mel_head = 0
        self._energy_env: np.ndarray | None = None
        # Per-env episode physics trace for exact WorldSonus 48 kHz offline dubbing
        self._traces: list[ContactTrace] = []
        super().__init__(cfg)
        self._spectrum, self._decay = self._material_spectrum()
        self._friction_ramp = np.linspace(
            0.2, 1.0, int(self.cfg.n_mels), dtype=np.float32
        )

    def __str__(self) -> str:
        return (
            f"audio sensor '{self.cfg.name}' ({self.cfg.audio_material}/{self.cfg.audio_mechanism}, "
            f"{self.cfg.sample_rate} Hz, {self.cfg.n_mels} mels, {self.num_instances} instance(s))"
        )

    @property
    def num_instances(self) -> int:
        return self._num_envs

    @property
    def data(self) -> AudioSensorData:
        self._update_outdated_buffers()
        return self._data

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        e = int(self._num_envs)
        self._prev_force = np.zeros((e,), dtype=np.float32)
        self._energy_env = np.zeros((e,), dtype=np.float32)
        frames = int(self.cfg.n_frames)
        self._mel_ring = np.full(
            (e, int(self.cfg.n_mels), 2 * frames),
            -8.0,
            dtype=np.float32,
        )
        self._mel_head = 0
        self._data.mel_patch = np.full(
            (e, int(self.cfg.n_mels), frames), -8.0, dtype=np.float32
        )
        self._data.force_n = np.zeros((e,), dtype=np.float32)
        self._data.speed_m_s = np.zeros((e,), dtype=np.float32)
        self._data.impulse_j = np.zeros((e,), dtype=np.float32)
        self._data.activity = np.zeros((e,), dtype=np.float32)
        self.reset_traces()

    def reset_traces(self) -> None:
        """Clear accumulated episode contact-driver traces (call at episode start)."""
        self._prev_time = -1.0
        self._fill_buffer(self._prev_force, 0.0)
        self._fill_buffer(self._energy_env, 0.0)
        self._fill_buffer(self._mel_ring, -8.0)
        self._mel_head = 0
        self._traces = [ContactTrace() for _ in range(int(self._num_envs))]

    @staticmethod
    def _fill_buffer(buffer: np.ndarray | None, value: float) -> None:
        if buffer is not None:
            buffer.fill(value)

    def _update_buffers_impl(self, env_mask: Any) -> None:
        # Contact force ingestion is pushed via `ingest(...)` from `read_sensed` or episode loop;
        # keep buffers finite even if read before the first contact step.
        if self._data.mel_patch is None and self._mel_ring is not None:
            frames = int(self.cfg.n_frames)
            self._data.mel_patch = np.empty_like(
                self._mel_ring[:, :, :frames]
            )
            self._publish_mel()

    def _material_spectrum(self) -> tuple[np.ndarray, float]:
        """Return `(n_mels,)` normalized spectral shape + decay rate for `cfg.audio_material`."""
        modes, decay, bright = _MATERIAL_PROFILES.get(
            str(self.cfg.audio_material), _MATERIAL_PROFILES["plastic_hard_2"]
        )
        freqs = self._mel_freqs
        spec = np.full_like(freqs, 0.04, dtype=np.float32)
        for k, f0 in enumerate(modes):
            bw = max(90.0, f0 * 0.18)
            amp = (1.0 / (1.0 + 0.35 * k)) * bright
            spec += amp * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        spec /= max(float(spec.max()), 1e-6)
        return spec, float(decay)

    def ingest(
        self,
        sim_time_s: float,
        force_n: np.ndarray | float,
        speed_m_s: np.ndarray | float = 0.0,
        fill_fraction: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        """Ingest one causal physics contact sample and update the rolling Log-Mel spectrogram patch."""
        e = int(self._num_envs)
        f_arr = np.broadcast_to(np.asarray(force_n, dtype=np.float32), (e,)).copy()
        f_arr = np.maximum(0.0, np.nan_to_num(f_arr, nan=0.0, posinf=0.0, neginf=0.0))
        v_arr = np.broadcast_to(np.asarray(speed_m_s, dtype=np.float32), (e,)).copy()
        v_arr = np.maximum(0.0, np.nan_to_num(v_arr, nan=0.0, posinf=0.0, neginf=0.0))
        fill_arr = np.broadcast_to(np.asarray(fill_fraction, dtype=np.float32), (e,)).copy()

        dt = (sim_time_s - self._prev_time) if self._prev_time >= 0.0 else (1.0 / 30.0)
        dt = float(np.clip(dt, 1e-4, 0.25))
        self._prev_time = float(sim_time_s)

        df = np.maximum(0.0, f_arr - self._prev_force)
        thresh = float(self.cfg.impulse_force_threshold_n)
        imp_mask = df > thresh
        # Impulse kinetic/contact energy proxy [J]: proportional to force jump * speed (with tap floor)
        imp_e = np.where(imp_mask, np.clip(0.0025 * df * (0.12 + v_arr), 1e-4, 0.5), 0.0).astype(np.float32)

        # Sliding/rubbing activity [0..1] strictly zero when force or speed is negligible
        activity = np.where((f_arr > 0.25) & (v_arr > 0.015), np.clip((f_arr * v_arr) / 1.5, 0.0, 1.0), 0.0).astype(np.float32)

        decay_factor = math.exp(-self._decay * dt)
        self._advance_mel(imp_e, activity, decay_factor)
        self._record_samples(
            sim_time_s, f_arr, v_arr, activity, fill_arr, imp_mask, imp_e
        )

        self._prev_force[:] = f_arr
        self._data.force_n = f_arr
        self._data.speed_m_s = v_arr
        self._data.impulse_j = imp_e
        self._data.activity = activity
        return self._data.mel_patch

    def _advance_mel(
        self,
        impulse_j: np.ndarray,
        activity: np.ndarray,
        decay_factor: float,
    ) -> None:
        energy = self._energy_env
        for index in range(len(energy)):
            energy[index] = (
                energy[index] * decay_factor
                + float(impulse_j[index]) * 28.0
                + float(activity[index]) * 0.45
            )
        friction = self._friction_ramp[None, :] * activity[:, None] * 0.35
        frames = np.maximum(
            1e-8, energy[:, None] * self._spectrum[None, :] + friction
        )
        frames = np.clip(np.log10(frames) * 2.0, -8.0, 0.0)
        head = int(self._mel_head)
        window = int(self.cfg.n_frames)
        self._mel_ring[:, :, head] = frames
        self._mel_head = (head + 1) % (2 * window)
        self._publish_mel()

    def _publish_mel(self) -> None:
        window = int(self.cfg.n_frames)
        end = int(self._mel_head)
        start = end - window
        if start < 0:
            tail = self._mel_ring[:, :, 2 * window + start:]
            split = tail.shape[-1]
            np.copyto(self._data.mel_patch[:, :, :split], tail)
            np.copyto(
                self._data.mel_patch[:, :, split:],
                self._mel_ring[:, :, :end],
            )
        else:
            np.copyto(
                self._data.mel_patch, self._mel_ring[:, :, start:end]
            )

    def _record_samples(
        self,
        time_s: float,
        force_n: np.ndarray,
        speed_m_s: np.ndarray,
        activity: np.ndarray,
        fill_fraction: np.ndarray,
        impulse_mask: np.ndarray,
        impulse_j: np.ndarray,
    ) -> None:
        for index in range(len(force_n)):
            impulse = float(impulse_j[index]) if impulse_mask[index] else None
            self._traces[index].append(
                float(time_s),
                float(force_n[index]),
                float(speed_m_s[index]),
                float(activity[index]),
                float(fill_fraction[index]),
                impulse,
            )

    def frames_mel(self) -> np.ndarray:
        """Return `(num_envs, n_mels, n_frames, 1)` float32 Log-Mel frames ready for OSL sensed/policy."""
        if self._data.mel_patch is None:
            return np.full((self._num_envs, int(self.cfg.n_mels), int(self.cfg.n_frames), 1), -8.0, dtype=np.float32)
        return self._data.mel_patch[..., None].astype(np.float32)

    def save_contact_driver(
        self,
        path: str | Path,
        *,
        env: int = 0,
        task_id: str = "osl_lab_real2sim",
        duration_s: float | None = None,
    ) -> Path:
        """Write exact `contact_driver.npz` compatible with official WorldSonus `step=256000` dubbing."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tr = self._traces[int(env)]
        values = tr.driver_arrays()
        times = values["times"]
        if times.size > 0:
            t0 = float(times[0])
            times = times - t0
            imp_t = values["impulse_times"] - t0
        else:
            times = np.array([0.0], dtype=np.float64)
            imp_t = np.zeros((0,), dtype=np.float64)
        dur = float(duration_s) if duration_s is not None else max(float(times[-1]) + 1.0 / 30.0, 0.2)
        meta = {
            "task_id": str(task_id),
            "material": str(self.cfg.audio_material),
            "mechanism": str(self.cfg.audio_mechanism),
            "prompt": str(self.cfg.audio_prompt),
            "sample_rate": int(self.cfg.sample_rate),
            "mass_kg": 0.22,
            "damping_scale": 1.0,
        }
        np.savez_compressed(
            p,
            times=times,
            force_n=values["force_n"],
            speed_m_s=values["speed_m_s"],
            activity=values["activity"],
            fill_fraction=values["fill_fraction"],
            impulse_times=imp_t,
            impulse_energy_j=values["impulse_energy_j"],
            duration_s=np.array([dur], dtype=np.float64),
            audio_meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        )
        return p


class AudioKind(SensorKind):
    """The audio kind (`kind: audio`): contact-driven online Log-Mel + WorldSonus 48 kHz driver."""

    name = "audio"
    fields = AUDIO_FIELDS
    roles = (ROLE_OBSERVE, ROLE_RECORD)

    def field(self, name: str) -> str:
        return audio_entity_name(name)

    def frames(self, sensor: Any) -> Any:
        return sensor.frames_mel()

    def build(self, entry: SensorCfg, **context: Any) -> AudioSensorCfg:
        robot = str(context.get("robot_prim_path", "{ENV_REGEX_NS}/Robot"))
        return AudioSensorCfg(
            prim_path=robot,
            name=entry.name,
            audio_material=str(entry.audio_material or "plastic_hard_2"),
            audio_mechanism=str(entry.audio_mechanism or "impact"),
            audio_prompt=str(entry.audio_prompt or "A robotic arm manipulates objects on a matte laboratory workbench."),
            sample_rate=int(entry.sample_rate or 48000),
            n_mels=int(entry.n_mels or 64),
            update_period=0.0 if entry.update_period is None else float(entry.update_period),
        )


AUDIO_KIND: AudioKind = AudioKind()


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
    """Render a clean diagnostic plot of contact force, Log-Mel spectrogram, and optional 48 kHz waveform."""
    from PIL import Image, ImageDraw
    from sensetwin.sensors.tactile.tactile_viz import turbo_depth_rgb

    w, h = 920, 420
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 30], fill=(236, 240, 246))
    draw.text((12, 8), title, fill=(22, 32, 48))

    # Top panel: Contact Force [N] & optional 48 kHz waveform overlay
    x0, x1 = 48, w - 20
    y0, y1 = 44, 176
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(200, 210, 224))
    t = np.asarray(times, dtype=np.float32)
    f = np.asarray(force_n, dtype=np.float32)
    if len(f) >= 2:
        f_max = max(float(f.max()), 1.0)
        pts = []
        for i in range(len(f)):
            px = x0 + int((x1 - x0) * i / max(len(f) - 1, 1))
            py = y1 - 8 - int((y1 - y0 - 16) * (f[i] / f_max))
            pts.append((px, py))
        draw.line(pts, fill=(37, 99, 235), width=2)
        draw.text((x0 + 8, y0 + 6), f"Newton Contact Force (peak={float(f.max()):.2f} N)", fill=(37, 99, 235))

    if wav_mono is not None and len(wav_mono) > 100:
        wy0, wy1 = 190, 278
        draw.rectangle([x0, wy0, x1, wy1], fill=(255, 255, 255), outline=(200, 210, 224))
        mid = (wy0 + wy1) // 2
        bins = x1 - x0
        step = max(1, len(wav_mono) // bins)
        pk = max(float(np.abs(wav_mono).max()), 1e-4)
        for bx in range(bins):
            seg = wav_mono[bx * step : (bx + 1) * step]
            if seg.size == 0:
                continue
            hi = int((wy1 - wy0 - 10) * 0.5 * (float(seg.max()) / pk))
            lo = int((wy1 - wy0 - 10) * 0.5 * (float(seg.min()) / pk))
            draw.line([(x0 + bx, mid - hi), (x0 + bx, mid - lo)], fill=(16, 185, 129), width=1)
        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(wav_mono ** 2))), 1e-9))
        draw.text((x0 + 8, wy0 + 6), f"WorldSonus 48 kHz Waveform (peak={pk:.2f}, rms={rms_db:.1f} dBFS)", fill=(5, 150, 105))
        my0, my1 = 290, h - 16
    else:
        my0, my1 = 192, h - 16

    # Bottom panel: Log-Mel spectrogram
    mel = np.asarray(mel_history, dtype=np.float32)  # (n_mels, T)
    if mel.ndim == 2 and mel.size > 0:
        norm = np.clip((mel + 8.0) / 8.0, 0.0, 1.0)[::-1]
        spec_rgb = turbo_depth_rgb(norm)
        spec_im = Image.fromarray(spec_rgb).resize((x1 - x0, my1 - my0), Image.Resampling.BILINEAR)
        img.paste(spec_im, (x0, my0))
        draw.rectangle([x0, my0, x1, my1], outline=(200, 210, 224))
        draw.text((x0 + 8, my0 + 6), f"Log-Mel Spectrogram ({mel.shape[0]} mels x {mel.shape[1]} frames)", fill=(255, 255, 255))

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
    return np.asarray(img, dtype=np.uint8)
