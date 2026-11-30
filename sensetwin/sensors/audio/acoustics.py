"""Offline, seedable audio from measured impact events (docs/04-hardware §16)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import shutil
import wave

import numpy as np



@dataclass(frozen=True)
class ImpactEvent:
    time_s: float
    pair: tuple[str, str]
    position_world_m: tuple[float, float, float]
    speed_m_s: float
    force_world_n: tuple[float, float, float]
    impulse_estimate_ns: tuple[float, float, float]
    physics_dt_s: float

    def __post_init__(self):
        if any(len(vector) != 3 for vector in (
                self.position_world_m, self.force_world_n, self.impulse_estimate_ns)):
            raise ValueError("impact position, force and impulse must each have three components")
        numbers = (self.time_s, self.speed_m_s, self.physics_dt_s,
                   *self.position_world_m, *self.force_world_n, *self.impulse_estimate_ns)
        if not np.isfinite(numbers).all() or self.time_s < 0 or self.speed_m_s < 0 or self.physics_dt_s <= 0:
            raise ValueError("impact values must be finite, with nonnegative time/speed and positive dt")
        if len(self.pair) != 2 or any(not name for name in self.pair):
            raise ValueError("impact requires two named bodies")


class ContactOnset:
    """Threshold crossing for one body pair; persistent support is not repeated sound."""

    def __init__(self, threshold_n=1.0):
        if not np.isfinite(threshold_n) or threshold_n <= 0:
            raise ValueError("threshold must be positive N")
        self.threshold_n = float(threshold_n)
        self.touching = False

    def sample(self, *, time_s, pair, position_world_m, speed_m_s, force_world_n, physics_dt_s):
        force = np.asarray(force_world_n, dtype=float)
        if force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("force must be a finite world vector")
        active = np.linalg.norm(force) >= self.threshold_n
        onset = active and not self.touching
        self.touching = bool(active)
        if not onset or speed_m_s <= 0:
            return None
        return ImpactEvent(float(time_s), tuple(pair), tuple(position_world_m), float(speed_m_s),
                           tuple(force), tuple(force * physics_dt_s), float(physics_dt_s))


class ClatterImpact:
    """Seeded Core API through a small .NET 8 CLI; no startup-hook dependency."""

    def __init__(self, executable, assembly, *, primary="glass_1", secondary="stone_4",
                 mass_kg=1.0, sample_rate=44100, simulation_gain=.9):
        self.executable = Path(shutil.which(str(executable)) or executable).resolve()
        self.assembly = Path(assembly).resolve()
        for path in (self.executable, self.assembly):
            if not path.is_file():
                raise FileNotFoundError(path)
        if mass_kg <= 0 or not np.isfinite(mass_kg) or sample_rate <= 0 or not 0 < simulation_gain <= .99:
            raise ValueError("invalid acoustic mass, sample rate or simulation gain")
        self.primary, self.secondary = primary, secondary
        self.mass_kg, self.sample_rate, self.simulation_gain = mass_kg, int(sample_rate), simulation_gain

    def __call__(self, event, seed):
        result = subprocess.run(
            [str(self.executable), str(self.assembly), self.primary, self.secondary, str(event.speed_m_s),
             str(self.mass_kg), str(int(seed)), str(self.sample_rate), str(self.simulation_gain)],
            capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError("Clatter failed: " + result.stderr.decode(errors="replace"))
        if not result.stdout or result.stdout.startswith(b"A command-line"):
            raise ValueError("Clatter did not return audio samples")
        if len(result.stdout) % 2:
            raise ValueError("Clatter returned an incomplete int16 sample")
        # Fresh upstream Impact fixes its first amplitude; supply the stated velocity excitation.
        return (np.frombuffer(result.stdout, dtype="<i2").astype(np.float64) / 32768.
                * event.speed_m_s)  # reference speed = 1 m/s


def synthesize(events, synthesizer, *, duration_s, sample_rate=44100, seed=0, mix_gain=.25):
    """Place unnormalized waveforms on the simulation clock; refuse clipping/truncation."""
    if not np.isfinite(duration_s) or duration_s <= 0 or sample_rate <= 0 or not 0 < mix_gain <= 1:
        raise ValueError("invalid duration, sample rate or mix gain")
    if getattr(synthesizer, "sample_rate", sample_rate) != sample_rate:
        raise ValueError("synthesizer sample rate differs from the output clock")
    waveforms = np.zeros(round(duration_s * sample_rate), dtype=np.float64)
    placements = []
    previous = -1.
    for index, event in enumerate(events):
        if event.time_s < previous or event.time_s >= duration_s:
            raise ValueError("events must be sorted and fall inside the output interval")
        previous = event.time_s
        start = round(event.time_s * sample_rate)
        samples = np.asarray(synthesizer(event, (int(seed) + index) % 2147483647), dtype=np.float64)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("synthesizer must return finite mono audio")
        if start + len(samples) > len(waveforms):
            raise ValueError("audio tail exceeds duration; increase the capture duration")
        waveforms[start:start + len(samples)] += samples * mix_gain
        nonzero = np.flatnonzero(samples)
        placements.append({"event_time_s": event.time_s, "start_sample": start,
                           "placement_error_s": start / sample_rate - event.time_s,
                           "first_nonzero_sample": int(start + nonzero[0]) if len(nonzero) else None,
                           "sample_count": len(samples)})
    if np.max(np.abs(waveforms), initial=0) >= 1.:
        raise ValueError("audio exceeds PCM range; lower the fixed mix gain")
    pcm = np.rint(waveforms * 32767).astype("<i2")
    return pcm, placements


def write_wav(path, pcm, sample_rate=44100):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
