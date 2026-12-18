"""Contact-driven spatial audio sensor (``kind: audio``).
The online causal Log-Mel algorithm is unchanged. Each named sensor also
resolves a world or scene-bound microphone pose and exports it with the exact
WorldSonus contact driver.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from sensetwin.sensors.audio.contact_trace import ContactTrace
from sensetwin.sensors.audio.audio_driver import (
    AudioSensorData, record_trace, render_audio_diagnostic,
    reset_sensor_traces, save_contact_driver, trace_mask,
)
from sensetwin.sensors.audio.audio_entry import (
    AUDIO_ENTITY_PREFIX, AUDIO_RENDERERS, audio_entity_name,
    resolve_audio_renderer,
)
from sensetwin.sensors.audio.audio_pose import (
    validate_audio_pose, validate_world_poses,
)
from sensetwin.sensors.audio.sampler import AudioDeviceSamplerMixin
from sensetwin.sim.audio.excitation import (
    elapsed_duration, excitation, friction_spectrum, linear_spectrum,
    resolve_excitation_config, sanitize_excitation, step_energy,
)
from sensetwin.sim.audio.materials import material_spectrum, mel_center_freqs
from sensetwin.sim.backends import SensorBaseCfg, configclass, resolve_symbol
from sensetwin.sensors.kinds import (
    AUDIO_FIELDS, ROLE_OBSERVE, ROLE_RECORD, SensorCfg, SensorKind,
)
__all__ = [
    "AUDIO_ENTITY_PREFIX", "AUDIO_FIELDS", "AUDIO_KIND", "AUDIO_RENDERERS",
    "AudioKind", "AudioSensor", "AudioSensorCfg", "AudioSensorData",
    "audio_entity_name", "render_audio_diagnostic", "resolve_audio_renderer"]
_DEFAULT_PROMPT = (
    "A robotic arm manipulates objects on a matte laboratory workbench."
)
def _vector(value: Any, count: int) -> np.ndarray:
    values = np.asarray(value, dtype=np.float32)
    return np.broadcast_to(values, (count,)).copy()
def _valid_envs(pose: np.ndarray, env_mask: np.ndarray | None,
                time_valid: bool) -> np.ndarray:
    valid = np.isfinite(pose).all(axis=1)
    if env_mask is not None:
        mask = np.asarray(env_mask, dtype=bool)
        if mask.shape != valid.shape:
            raise ValueError("env_mask has an invalid shape")
        valid &= mask
    return valid & time_valid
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
    renderer: str = "worldsonus"
    sample_rate: int = 48000
    n_mels: int = 64
    n_frames: int = 16
    impulse_force_threshold_n: float = 0.65
    update_period: float = 0.0
class AudioSensor(resolve_symbol("SensorBase")[0], AudioDeviceSamplerMixin):
    """Causal contact-physics audio sensor with a resolved microphone pose."""
    cfg: AudioSensorCfg
    def __init__(self, cfg: AudioSensorCfg):
        cfg.renderer = resolve_audio_renderer(cfg.renderer)
        self._data = AudioSensorData()
        material, threshold = resolve_excitation_config(
            cfg.audio_material, cfg.impulse_force_threshold_n,
            "plastic_hard_2", 0.65,
        )
        self._mel_freqs = mel_center_freqs(int(cfg.n_mels))
        self._material_spectrum, self._decay = material_spectrum(
            self._mel_freqs, material)
        self._friction_spectrum = friction_spectrum(int(cfg.n_mels), np,
                                                    dtype=np.float32)
        self._impulse_threshold = threshold
        self._prev_force: np.ndarray | None = None
        self._prev_time: float = -1.0
        self._mel_ring: np.ndarray | None = None
        self._energy_env: np.ndarray | None = None
        self._valid_mask: np.ndarray | None = None
        self._pose_w: np.ndarray | None = None
        self._device_sampler = None
        self._traces: list[ContactTrace] = []
        self._trace_mask = np.zeros((0,), dtype=bool)
        self._trace_spool_factory = None
        self._trace_spools: list[Any | None] = []
        self._trace_record_factory = None
        self._trace_seq: list[int] = []
        self._telemetry = None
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
    def valid_mask(self) -> np.ndarray:
        """Return a copy of the latest legacy per-environment validity."""
        if self._valid_mask is None:
            return np.zeros((int(self._num_envs),), dtype=bool)
        return self._valid_mask.copy()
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
        self._valid_mask = np.zeros((e,), dtype=bool)
        self._mel_ring = np.full(
            (e, int(self.cfg.n_mels), int(self.cfg.n_frames)),
            -8.0, dtype=np.float32)
        self._data.mel_patch = self._mel_ring.copy()
        self._data.force_n = np.zeros((e,), dtype=np.float32)
        self._data.speed_m_s = np.zeros((e,), dtype=np.float32)
        self._data.impulse_j = np.zeros((e,), dtype=np.float32)
        self._data.activity = np.zeros((e,), dtype=np.float32)
        self._trace_mask = np.zeros((e,), dtype=bool)
        self._trace_spools = [None for _ in range(e)]
        self._trace_seq = [0 for _ in range(e)]
        self._traces = [ContactTrace() for _ in range(e)]
        self.reset_traces()
    def reset_traces(self, env_mask=None) -> None:
        """Clear selected diagnostic traces and online episode state."""
        reset_sensor_traces(self, env_mask)
        if self._valid_mask is not None:
            mask = trace_mask(env_mask, int(self._num_envs))
            self._valid_mask[mask] = False
    def set_trace_intent(self, enabled=True, env_mask=None) -> None:
        """Opt selected environments into contact-driver trace capture."""
        self._trace_mask[:] = trace_mask(env_mask, int(self._num_envs))
        if not enabled:
            self._trace_mask.fill(False)
    def set_trace_spool(self, factory, record_factory) -> None:
        """Inject strict per-environment storage and a record builder."""
        self._trace_spool_factory = factory
        self._trace_record_factory = record_factory
    def set_telemetry(self, telemetry) -> None:
        """Inject the runtime diagnostic protocol without importing runtime."""
        self._telemetry = telemetry
    def _diagnostic(self, name, value) -> None:
        try:
            if self._telemetry is not None:
                self._telemetry.scalar(name, value)
        except Exception:
            return
    def _update_buffers_impl(self, env_mask: Any) -> None:
        if self._data.mel_patch is None and self._mel_ring is not None:
            self._data.mel_patch = self._mel_ring.copy()
    def _duration(self, sim_time_s: float) -> tuple[np.ndarray, bool]:
        current = float(sim_time_s)
        time_valid = bool(np.isfinite(current))
        duration = elapsed_duration(current, self._prev_time, np)
        return duration, time_valid
    def ingest(
        self,
        sim_time_s: float,
        force_n: np.ndarray | float,
        speed_m_s: np.ndarray | float = 0.0,
        fill_fraction: np.ndarray | float = 0.0,
        *,
        env_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ingest one sample; invalid lanes freeze history and publish zero."""
        pose = self.pose_w()
        count = int(self._num_envs)
        force = sanitize_excitation(_vector(force_n, count), np)
        speed = sanitize_excitation(_vector(speed_m_s, count), np)
        fill = _vector(fill_fraction, count)
        fill = np.nan_to_num(fill, nan=0.0, posinf=0.0, neginf=0.0)
        duration, time_valid = self._duration(sim_time_s)
        valid = _valid_envs(pose, env_mask, time_valid)
        impulse, activity = excitation(
            force, speed, self._prev_force, self._impulse_threshold, np
        )
        driven = step_energy(
            self._energy_env, impulse, activity, duration, self._decay, np
        )
        energy = np.where(valid, driven, self._energy_env)
        previous_force = np.where(valid, force, self._prev_force)
        impulse = np.where(valid, impulse, 0.0).astype(np.float32)
        activity = np.where(valid, activity, 0.0).astype(np.float32)
        linear = linear_spectrum(
            energy, activity, self._material_spectrum,
            self._friction_spectrum, np,
        )
        mel = np.clip(np.log10(linear) * 2.0, -8.0, 0.0)
        self._mel_ring[valid, :, :-1] = self._mel_ring[valid, :, 1:]
        self._mel_ring[valid, :, -1] = mel[valid]
        self._energy_env[:] = energy
        self._prev_force[:] = previous_force
        self._valid_mask[:] = valid
        if time_valid:
            self._prev_time = float(sim_time_s)
        zero = np.zeros_like(force)
        np.copyto(self._data.mel_patch, self._mel_ring)
        self._data.force_n = np.where(valid, force, zero)
        self._data.speed_m_s = np.where(valid, speed, zero)
        self._data.impulse_j = impulse
        self._data.activity = activity
        self._record_valid(
            valid, sim_time_s, force, speed, fill, activity, impulse, pose
        )
        if self._telemetry is not None:
            self._diagnostic("audio.force_sum", float(force.sum()))
        return self._data.mel_patch
    def _record_valid(
        self, valid, time_s, force, speed, fill, activity, impulse, pose
    ) -> None:
        if not self._trace_mask.any():
            return
        for index in np.flatnonzero(valid & self._trace_mask):
            record_trace(
                self, int(index), time_s, force, speed, activity, fill,
                impulse > 0.0, impulse, pose,
            )
    def frames_mel(self) -> np.ndarray:
        """Return ``(E, n_mels, n_frames, 1)`` float32 Log-Mel frames."""
        if self._data.mel_patch is None:
            return np.full(
                (self._num_envs, int(self.cfg.n_mels),
                 int(self.cfg.n_frames), 1), -8.0, dtype=np.float32)
        return self._data.mel_patch[..., None].astype(np.float32)
    def save_contact_driver(
        self, path: str | Path, *, env: int = 0,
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
            renderer=resolve_audio_renderer(entry.renderer),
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
