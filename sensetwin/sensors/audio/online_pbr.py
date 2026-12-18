"""Stream solved contacts into causal per-microphone pressure features."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np

from .automatic_contact_apply import StreamingApplyTransformer
from .automatic_contact_stream import ContactWindow
from .pbr_engine.physics.group.frames import GroupObjectFrame
from .pbr_engine.render.session import RenderSession

SR = 48000
FFT = 1024
HOP = 200


def _renderer():
    from .pbr_engine import PBRAcousticLibrary, PBRPhysicalRenderer
    from pathlib import Path
    path = os.environ.get("SENSETWIN_PBR_SDT_LIBRARY")
    if not path:
        from scripts.build_native import library_path
        from sensetwin.paths import REPO_ROOT
        path = library_path(REPO_ROOT / "build" / "native", "pbr_principled")
    return PBRPhysicalRenderer(PBRAcousticLibrary(), Path(path))


class CausalMel:
    """Keep only the FFT overlap and the latest complete feature frames."""

    def __init__(self, bins, frames):
        self.history = np.zeros(FFT - HOP)
        self.patch = np.full((bins, frames), -8.0, np.float32)
        self.window = np.hanning(FFT + 1)[:-1]
        self.window /= self.window.sum()
        hz = np.geomspace(760, 20700, bins + 2) - 700
        edges = np.floor((FFT + 1) * hz / SR)
        left = edges[:-2, None]
        center = np.maximum(edges[1:-1, None], left + 1)
        right = np.maximum(edges[2:, None], center + 1)
        x = np.arange(FFT // 2 + 1)
        up = (x - left) / (center - left)
        down = (right - x) / (right - center)
        self.bank = np.maximum(0, np.minimum(up, down))

    def push(self, pressure):
        if not np.isfinite(pressure).all():
            raise ValueError("non-finite PBR pressure")
        data = np.concatenate((self.history, pressure))
        if data.size < FFT:
            self.history = data
            return self.patch.copy()
        rows = np.lib.stride_tricks.sliding_window_view(data, FFT)[::HOP]
        self.history = data[len(rows) * HOP:].copy()
        power = np.abs(np.fft.rfft(rows * self.window)) ** 2
        mel = np.log10(self.bank @ power.T + 1e-8)
        merged = np.concatenate((self.patch, mel), axis=1)
        self.patch[:] = merged[:, -self.patch.shape[1]:]
        return self.patch.copy()


class OnlinePBR:
    """Apply and render the current interval once across all microphones."""

    def __init__(self, observer, sensors, seed, renderer=None):
        self.observer = observer
        self.sensors = sensors
        self.seed = seed
        self.previous = observer.objects()
        self.mic = observer.microphone_frame(0.0)
        self.index = -1
        self.origin = None
        self.features = tuple(
            CausalMel(s.cfg.n_mels, s.cfg.n_frames) for s in sensors)
        self.session = RenderSession(
            renderer or _renderer(), ".", channels=len(sensors))
        cfg = observer.contacts
        reader = SimpleNamespace(
            cfg=cfg, manifest={"policy": cfg.runtime_policy()})
        self.transformer = StreamingApplyTransformer(
            None, reader, self, self)

    def write_event(self, event):
        """The capture spool owns durable evidence."""
        self.events += 1

    def write_chunk(self, chunk):
        """Count applied friction without retaining rows."""
        self.chunks += 1

    def publish_initial(self):
        """Publish empty history at reset before any interval exists."""
        if self.index != -1:
            raise RuntimeError("contact clock reset without PBR reset")
        for sensor, mel in zip(self.sensors, self.features, strict=True):
            sensor.publish_pressure_features(mel.patch)

    def advance(self, batch):
        if batch is None:
            raise RuntimeError("PBR features require solved contacts")
        if batch.sample_index == self.index:
            return
        self._require_next(batch)
        self._advance(self._local_batch(batch))

    def _local_batch(self, batch):
        if self.origin is None:
            self.origin = batch.time_s - batch.duration_s
        if abs(self.origin) < 1e-10:
            return batch
        return _rebase(batch, self.origin)

    def _require_next(self, batch):
        if batch.sample_index != self.index + 1:
            raise ValueError("nonconsecutive online contact evidence")

    def _advance(self, batch):
        start = self.session.position
        dt = batch.duration_s
        stop = round((batch.sample_index + 1) * dt * SR)
        if abs(batch.time_s * SR - stop) > 0.5:
            raise ValueError("contact clock disagrees with online audio")
        observation = self._scene(dt)
        observed = SimpleNamespace(
            observation=observation, start_sample=start, stop_sample=stop,
            pre_roll_start_sample=start, sample_rate=SR)
        i = batch.sample_index
        window = ContactWindow(i, i + 1, i, i + 1, (batch,), i)
        self.events = self.chunks = 0
        # Live batches use zero-based indices without a carry batch.
        self.transformer.first = True
        applied = self.transformer._apply(window, observed)
        pressure = self.session.render_core(
            applied.observation, start, core_count=stop - start)
        for sensor, mel, channel in zip(
                self.sensors, self.features, pressure, strict=True):
            sensor.publish_pressure_features(mel.push(channel))
        self.session.position = stop
        self.index = i

    def _scene(self, dt):
        objects = self.observer.objects()
        mic = self.observer.microphone_frame(dt)
        scene = self.observer.observation(
            dt, self.seed, self.previous,
            (GroupObjectFrame(0.0, self.previous),
             GroupObjectFrame(dt, objects)), (self.mic, mic))
        self.previous = objects
        self.mic = replace(mic, time_s=0.0)
        return scene


def _rebase(batch, origin):
    """A simulation clock can continue across explicit episode resets."""
    current = replace(batch, time_s=batch.time_s - origin)
    forces = getattr(batch, "substep_forces", None)
    if forces is not None:
        times = forces["substep_time_s"] - origin
        return replace(current, substep_forces=dict(
            forces, substep_time_s=times))
    return current
