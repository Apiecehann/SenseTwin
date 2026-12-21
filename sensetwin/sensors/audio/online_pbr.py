"""Stream solved contacts into causal per-microphone pressure features."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np

from .acquisition import Acquisition
from .audio_entry import measurement_model
from .microphone_models import resolve_microphone
from .automatic_contact_apply import StreamingApplyTransformer
from .automatic_contact_stream import ContactWindow
from .online_stage import accept_step, publish_patches, trial_step
from .pbr_engine.physics.group.frames import GroupObjectFrame
from .strict_session import PointHistory, acquisition_input, feature_session

SR = 48000
FFT = 1024
HOP = 200


def _renderer(level='off'):
    from .strict_session import StrictRenderer
    return StrictRenderer(contact_renderer().native_batch, level)


def contact_renderer(*, mode_limit=None):
    """Create an independent live or replay solver at fixed resolution."""
    from .pbr_engine import PBRAcousticLibrary, PBRPhysicalRenderer
    from .pbr_engine.render.contact_resolution import LimitedContactRenderer
    from pathlib import Path
    path = os.environ.get("SENSETWIN_PBR_SDT_LIBRARY")
    if not path:
        from scripts.build_native import library_path
        from sensetwin.paths import REPO_ROOT
        path = library_path(REPO_ROOT / "build" / "native", "pbr_principled")
    if mode_limit is None:
        return PBRPhysicalRenderer(PBRAcousticLibrary(), Path(path))
    return LimitedContactRenderer(
        PBRAcousticLibrary(), Path(path), mode_limit=mode_limit)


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

    def push(self, samples):
        if not np.isfinite(samples).all():
            raise ValueError("non-finite microphone samples")
        data = np.concatenate((self.history, samples))
        if data.size < FFT:
            self.history = data
            return self.patch.copy()
        rows = np.lib.stride_tricks.sliding_window_view(data, FFT)[::HOP]
        self.history = data[len(rows) * HOP:].copy()
        power = np.abs(np.fft.rfft(rows * self.window)) ** 2
        mel = np.log10(self.bank @ power.T + 1e-8)
        merged = np.concatenate((self.patch, mel), axis=1)
        self.patch = merged[:, -self.patch.shape[1]:].astype(np.float32)
        return self.patch.copy()


def feature_patches(features, samples):
    return tuple(mel.push(channel) for mel, channel in zip(
        features, samples, strict=True))


class IntervalCounts:
    """Count interval activity without retaining telemetry."""

    events = chunks = 0

    def write_event(self, event):
        """The capture spool owns durable evidence."""
        self.events += 1

    def write_chunk(self, chunk):
        """Count applied friction without retaining rows."""
        self.chunks += 1


class FeatureIntervals(IntervalCounts):
    """Stage a control interval until all pressure features are ready."""

    def __init__(self, reader, shapes, renderer, *, models=None, seed=0):
        self.index = -1
        self._pressure = None
        self.features = tuple(CausalMel(*shape) for shape in shapes)
        count = len(self.features)
        if models is None:
            models = (resolve_microphone("empirical_reference"),) * count
        self.models = tuple(models)
        if len(self.models) != count:
            raise ValueError("inconsistent microphone model count")
        self.session = feature_session(renderer, count, self.models)
        self.acquisition = Acquisition(self.models, seed=seed)
        self.digital = None
        self.intervals = ContactIntervals(reader, self, self)

    def process(self, batch, scene=None, validate=None):
        counts = IntervalCounts()
        trial = trial_step(self, counts)
        applied = trial.intervals.apply(batch, scene or trial._scene)
        if validate is not None:
            validate(applied.observation)
        pressure = render_interval(trial.session, applied)
        signal = acquisition_input(trial.session.renderer, pressure)
        trial.digital = trial.acquisition.process(signal)
        patches = feature_patches(trial.features, trial.digital.samples)
        trial.session.position = applied.stop_sample
        trial.index = batch.sample_index
        trial._pressure = pressure.copy()
        result = pressure.copy()
        if scene is None:
            publish_patches(self.sensors, patches)
        accept_step(self, trial, counts)
        return result, patches


class OnlinePBR(FeatureIntervals):
    """Apply and render the current interval once across all microphones."""

    def __init__(self, observer, sensors, seed, renderer=None):
        self.observer = observer
        self.sensors = sensors
        self.seed = seed
        self.previous = observer.objects()
        self.mic = observer.microphone_frame(0.0)
        cfg = observer.contacts
        reader = SimpleNamespace(
            cfg=cfg, manifest={"policy": cfg.runtime_policy()})
        shapes = ((s.cfg.n_mels, s.cfg.n_frames) for s in sensors)
        models = tuple(measurement_model(s.cfg) for s in sensors)
        if renderer is None:
            renderer = _renderer(getattr(cfg, "rigid_work", "off"))
        super().__init__(reader, shapes, renderer, models=models, seed=seed)

    def publish_initial(self):
        """Publish empty history at reset before any interval exists."""
        if self.index != -1:
            raise RuntimeError("contact clock reset without PBR reset")
        publish_patches(self.sensors, (m.patch.copy() for m in self.features))

    def advance(self, batch):
        if batch is None:
            raise RuntimeError("PBR features require solved contacts")
        if batch.sample_index == self.index:
            return self._pressure.copy()
        return self.process(batch)[0]

    def _scene(self, dt, start, stop):
        objects = self.observer.objects()
        mic = self.observer.microphone_frame(dt)
        scene = self.observer.observation(
            dt, self.seed, self.previous,
            (GroupObjectFrame(0.0, self.previous),
             GroupObjectFrame(dt, objects)), (self.mic, mic))
        self.previous = objects
        self.mic = replace(mic, time_s=0.0)
        return scene


class ContactIntervals:
    """Apply exactly one zero-based control batch at each audio boundary."""

    def __init__(self, reader, events, chunks):
        self.transformer = StreamingApplyTransformer(
            None, reader, events, chunks)
        self.index = 0
        self.origin = None
        self.start = 0
        self.elapsed = 0.0

    def apply(self, batch, scene):
        i = self.index
        if batch.sample_index != i:
            raise ValueError("nonconsecutive online contact evidence")
        batch = self._local_batch(batch)
        dt = batch.duration_s
        elapsed = self.elapsed + dt
        stop = round(elapsed * SR)
        if abs(batch.time_s * SR - stop) > 0.5:
            raise ValueError("contact clock disagrees with online audio")
        observation = scene(dt, self.start, stop)
        observed = SimpleNamespace(
            observation=replace(observation, n_samples=stop - self.start),
            start_sample=self.start, stop_sample=stop,
            pre_roll_start_sample=self.start, sample_rate=SR)
        window = ContactWindow(i, i + 1, i, i + 1, (batch,), i)
        # A single increment never includes the preceding carry batch.
        self.transformer.first = True
        audible = replace(
            window, start_sample=self.start, stop_sample=stop,
            pre_roll_start_sample=self.start, tail_stop_sample=stop)
        applied = self.transformer._apply(window, observed, audible)
        self.elapsed = elapsed
        self.index += 1
        self.start = stop
        return applied

    def _local_batch(self, batch):
        if self.origin is None:
            self.origin = batch.time_s - batch.duration_s
        if abs(self.origin) < 1e-10:
            return batch
        return _rebase(batch, self.origin)


def _rebase(batch, origin):
    """A simulation clock can continue across explicit episode resets."""
    return replace(
        batch, time_s=batch.time_s - origin,
        member_motion=_motion(batch.member_motion, origin),
        substep_forces=_shift(batch.substep_forces, origin),
        contact_points=_shift_points(batch.contact_points, origin))


def _shift_points(data, origin):
    from .automatic_contact_solve import seal, validate_solve
    if data is None:
        return None
    validate_solve(data, int(data["point_count"].sum()))
    shifted = _shift(data, origin)
    seal(shifted)
    return shifted


def _motion(record, origin):
    if record is None:
        return None
    members = tuple(replace(row, time_s=row.time_s - origin)
                    for row in record.members)
    return replace(record, time_s=record.time_s - origin, members=members)


def _shift(rows, origin):
    if rows is None:
        return None
    return dict(rows, substep_time_s=rows["substep_time_s"] - origin)


def render_interval(session, window):
    if isinstance(session.renderer, PointHistory):
        session.window_count += 1
        return session.renderer.render(
            window, session.position, session.channels)
    _require_bilateral_evidence(session, window)
    return session.render_core(
        window.observation, window.start_sample,
        core_count=window.stop_sample - window.start_sample)


def _require_bilateral_evidence(session, window) -> None:
    chunks = getattr(window, "friction_chunks", ())
    power = _maximum_friction_power(chunks)
    if (power > 1.0e-12
            and not getattr(window.observation, "friction_sources", ())):
        raise ValueError(
            "bilateral modal friction lacks measured sources "
            f"for maximum chunk power {power!r}")
    batch = getattr(session.renderer, "native_batch", None)
    if hasattr(session.renderer, "native_batch") and not callable(
            getattr(batch, "run", None)):
        raise ValueError("bilateral modal friction requires native batch ABI")


def _maximum_friction_power(chunks) -> float:
    maximum = 0.0
    for chunk in chunks:
        maximum = max(maximum, _chunk_power(chunk))
    return maximum


def _chunk_power(chunk) -> float:
    return max((_row_power(row) for row in getattr(chunk, "rows", ())),
               default=0.0)


def _row_power(row) -> float:
    if isinstance(row, dict):
        return row.get("power_w", 0.0)
    return getattr(row, "power_w", 0.0)
