"""Contact-driven spatial audio sensor (``kind: audio``).

The online causal Log-Mel algorithm is unchanged. Each named sensor also
resolves a world or scene-bound microphone pose and exports it with the exact
WorldSonus contact driver.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.sensors.audio.audio_driver import (
    AudioSensorData,
    material_spectrum,
    mel_center_freqs,
    record_trace,
    render_audio_diagnostic,
    reset_sensor_traces,
    save_contact_driver,
)
from sensetwin.sensors.audio.audio_pose import (
    validate_audio_pose,
    validate_world_poses,
)
from sensetwin.sensors.audio.sampler import AudioDeviceSamplerMixin
from sensetwin.sim.backends import SensorBaseCfg, configclass, resolve_symbol
from sensetwin.sensors.kinds import (
    AUDIO_FIELDS,
    ROLE_OBSERVE,
    ROLE_RECORD,
    SensorCfg,
    SensorKind,
)

__all__ = [
    "AUDIO_ENTITY_PREFIX", "AUDIO_FIELDS", "AUDIO_KIND", "AudioKind",
    "AudioSensor", "AudioSensorCfg", "AudioSensorData", "audio_entity_name",
    "render_audio_diagnostic",
]

AUDIO_ENTITY_PREFIX: str = "audio_"
_DEFAULT_PROMPT = (
    "A robotic arm manipulates objects on a matte laboratory workbench."
)


def audio_entity_name(name: str) -> str:
    text = str(name)
    if not text.isidentifier():
        raise ValueError(
            f"{text!r} is not an audio sensor name: use letters, digits, and "
            f"underscores (becomes scene entity audio_{text})"
        )
    return f"{AUDIO_ENTITY_PREFIX}{text}"


@configclass
class AudioSensorCfg(SensorBaseCfg):
    """Configuration for one placed contact-physics audio sensor."""

    class_type: type | str = "sensetwin.sensors.audio.audio_sensor:AudioSensor"

    name: str = "mic"
    bind: str = ""
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    audio_material: str = "plastic_hard_2"
    audio_mechanism: str = "impact"
    audio_prompt: str = _DEFAULT_PROMPT
    sample_rate: int = 48000
    n_mels: int = 64
    n_frames: int = 16
    impulse_force_threshold_n: float = 0.65
    update_period: float = 0.0

class AudioSensor(resolve_symbol("SensorBase")[0], AudioDeviceSamplerMixin):
    """Causal contact-physics audio sensor with a resolved microphone pose."""

    cfg: AudioSensorCfg

    def __init__(self, cfg: AudioSensorCfg):
        self._data = AudioSensorData()
        self._mel_freqs = mel_center_freqs(int(cfg.n_mels))
        self._prev_force: np.ndarray | None = None
        self._prev_time: float = -1.0
        self._mel_ring: np.ndarray | None = None
        self._energy_env: np.ndarray | None = None
        self._pose_w: np.ndarray | None = None
        self._device_sampler = None
        self._traces: list[dict[str, Any]] = []
        bind, pos, rot = validate_audio_pose(cfg.bind, cfg.pos, cfg.rot)
        cfg.bind, cfg.pos, cfg.rot = bind, pos, rot
        super().__init__(cfg)

    def __str__(self) -> str:
        return (
            f"audio sensor '{self.cfg.name}' ({self.cfg.audio_material}/"
            f"{self.cfg.audio_mechanism}, {self.cfg.sample_rate} Hz, "
            f"{self.cfg.n_mels} mels, {self.num_instances} instance(s))"
        )
    @property
    def num_instances(self) -> int:
        return self._num_envs

    @property
    def data(self) -> AudioSensorData:
        self._update_outdated_buffers()
        return self._data
    def set_pose_w(self, pose: Any) -> None:
        """Set one world ``(x, y, z, qx, qy, qz, qw)`` pose per env."""
        self._pose_w = validate_world_poses(pose, int(self._num_envs))

    def pose_w(self) -> np.ndarray:
        """Return a copy of the resolved world poses."""
        if self._pose_w is None and self.cfg.bind == "world":
            local = np.array((*self.cfg.pos, *self.cfg.rot), dtype=np.float32)
            return np.tile(local, (int(self._num_envs), 1))
        if self._pose_w is None:
            raise RuntimeError(
                f"Audio sensor {self.cfg.name!r} is bound to "
                f"{self.cfg.bind!r} and has no resolved runtime pose"
            )
        return self._pose_w.copy()

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        e = int(self._num_envs)
        self._prev_force = np.zeros((e,), dtype=np.float32)
        self._energy_env = np.zeros((e,), dtype=np.float32)
        self._mel_ring = np.full(
            (e, int(self.cfg.n_mels), int(self.cfg.n_frames)),
            -8.0,
            dtype=np.float32,
        )
        self._data.mel_patch = self._mel_ring.copy()
        self._data.force_n = np.zeros((e,), dtype=np.float32)
        self._data.speed_m_s = np.zeros((e,), dtype=np.float32)
        self._data.impulse_j = np.zeros((e,), dtype=np.float32)
        self._data.activity = np.zeros((e,), dtype=np.float32)
        self.reset_traces()

    def reset_traces(self) -> None:
        """Clear accumulated episode contact-driver and microphone traces."""
        reset_sensor_traces(self)

    def _update_buffers_impl(self, env_mask: Any) -> None:
        if self._data.mel_patch is None and self._mel_ring is not None:
            self._data.mel_patch = self._mel_ring.copy()
    def ingest(
        self,
        sim_time_s: float,
        force_n: np.ndarray | float,
        speed_m_s: np.ndarray | float = 0.0,
        fill_fraction: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        """Ingest one causal physics contact sample and update Log-Mel."""
        pose = self.pose_w()
        e = int(self._num_envs)
        f_arr = np.broadcast_to(
            np.asarray(force_n, dtype=np.float32), (e,)
        ).copy()
        f_arr = np.maximum(
            0.0, np.nan_to_num(f_arr, nan=0.0, posinf=0.0, neginf=0.0)
        )
        v_arr = np.broadcast_to(
            np.asarray(speed_m_s, dtype=np.float32), (e,)
        ).copy()
        v_arr = np.maximum(
            0.0, np.nan_to_num(v_arr, nan=0.0, posinf=0.0, neginf=0.0)
        )
        fill_arr = np.broadcast_to(
            np.asarray(fill_fraction, dtype=np.float32), (e,)
        ).copy()
        dt = (
            sim_time_s - self._prev_time
            if self._prev_time >= 0.0 else 1 / 30
        )
        dt = float(np.clip(dt, 1e-4, 0.25))
        self._prev_time = float(sim_time_s)
        df = np.maximum(0.0, f_arr - self._prev_force)
        imp_mask = df > float(self.cfg.impulse_force_threshold_n)
        imp_e = np.where(
            imp_mask,
            np.clip(0.0025 * df * (0.12 + v_arr), 1e-4, 0.5),
            0.0,
        ).astype(np.float32)
        activity = np.where(
            (f_arr > 0.25) & (v_arr > 0.015),
            np.clip((f_arr * v_arr) / 1.5, 0.0, 1.0),
            0.0,
        ).astype(np.float32)
        spec, decay = material_spectrum(
            self._mel_freqs, str(self.cfg.audio_material)
        )
        decay_factor = math.exp(-decay * dt)
        self._mel_ring[:, :, :-1] = self._mel_ring[:, :, 1:]
        for i in range(e):
            energy = (
                self._energy_env[i] * decay_factor
                + float(imp_e[i]) * 28.0
                + float(activity[i]) * 0.45
            )
            self._energy_env[i] = energy
            fric = np.linspace(
                0.2, 1.0, int(self.cfg.n_mels), dtype=np.float32
            ) * float(activity[i]) * 0.35
            frame_lin = np.maximum(1e-8, energy * spec + fric)
            self._mel_ring[i, :, -1] = np.clip(
                np.log10(frame_lin) * 2.0, -8.0, 0.0
            )
            record_trace(
                self, i, sim_time_s, f_arr, v_arr, activity, fill_arr,
                imp_mask, imp_e, pose,
            )
        self._prev_force[:] = f_arr
        self._data.mel_patch = self._mel_ring.copy()
        self._data.force_n = f_arr
        self._data.speed_m_s = v_arr
        self._data.impulse_j = imp_e
        self._data.activity = activity
        return self._data.mel_patch

    def frames_mel(self) -> np.ndarray:
        """Return ``(E, n_mels, n_frames, 1)`` float32 Log-Mel frames."""
        if self._data.mel_patch is None:
            return np.full(
                (
                    self._num_envs, int(self.cfg.n_mels),
                    int(self.cfg.n_frames), 1,
                ),
                -8.0,
                dtype=np.float32,
            )
        return self._data.mel_patch[..., None].astype(np.float32)
    def save_contact_driver(
        self,
        path: str | Path,
        *,
        env: int = 0,
        task_id: str = "osl_lab_real2sim",
        duration_s: float | None = None,
    ) -> Path:
        """Write the WorldSonus driver with microphone telemetry."""
        return save_contact_driver(
            self, path, env=env, task_id=task_id, duration_s=duration_s
        )

class AudioKind(SensorKind):
    """The placed-microphone audio kind."""

    name = "audio"
    fields = AUDIO_FIELDS
    roles = (ROLE_OBSERVE, ROLE_RECORD)

    def bind_frame(self) -> bool:
        return True
    def field(self, name: str) -> str:
        return audio_entity_name(name)
    def frames(self, sensor: Any) -> Any:
        return sensor.frames_mel()
    def build(self, entry: SensorCfg, **context: Any) -> AudioSensorCfg:
        robot = str(context.get("robot_prim_path", "{ENV_REGEX_NS}/Robot"))
        bind, pos, rot = validate_audio_pose(
            entry.bind, entry.pos or (0.0, 0.0, 0.0),
            entry.rot or (0.0, 0.0, 0.0, 1.0),
        )
        return AudioSensorCfg(
            prim_path=robot,
            name=entry.name,
            bind=bind,
            pos=pos,
            rot=rot,
            audio_material=str(entry.audio_material or "plastic_hard_2"),
            audio_mechanism=str(entry.audio_mechanism or "impact"),
            audio_prompt=str(entry.audio_prompt or _DEFAULT_PROMPT),
            sample_rate=int(entry.sample_rate or 48000),
            n_mels=int(entry.n_mels or 64),
            update_period=(
                0.0 if entry.update_period is None
                else float(entry.update_period)
            ),
        )


AUDIO_KIND: AudioKind = AudioKind()
