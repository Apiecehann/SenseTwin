"""Bounded member-pair statistical sliding surface source renderer."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math
import numpy as np

from ..core.friction_stream import aggregate_pair
from .listener import active_listener
from .statistical_friction_activity import (
    RELEASE_S, activity_mask, pair_mode, row_tracks,
)
from .statistical_friction_energy import (
    SURFACE_ETA, SURFACE_PRESSURE, FrictionEnergyLedger,
)
from .statistical_friction_geometry import (
    geometry_audit, geometry_dicts, pair_geometry_audit,
)
from .statistical_friction_plans import PairPlanCache
from .statistical_friction_texture import (
    STATION_COUNT, asperity_modulation, grain_modulation, microphone_phase,
    source_seed,
    station_noise, texture_window,
)

_CONTEXT = 96000


def friction_window_parameters(fmin_hz, rt60_s):
    """Resolve the fixed core/pre-roll/tail window from decay evidence."""
    pre_roll = min(2.0, max(0.5, 8.0 / max(float(fmin_hz), 1.e-12)))
    tail = min(4.0, 2.0 * max(float(rt60_s), 0.0))
    return {"core_s": 0.5, "pre_roll_s": pre_roll, "tail_s": tail}


@dataclass(frozen=True)
class StatisticalFrictionTrackHandle:
    """Stable pair/segment identity and nominal loading for one track."""
    source_id: str
    segment_id: str
    member_a: str
    member_b: str
    nominal_preload_n: float
    mode: str = "free"


class StatisticalFrictionRenderer:
    """Render fixed-window PCM without structural preparation or history."""
    def __init__(self, objects, *, sample_rate=48000, listeners=None,
                 cache=None, seed=0):
        self.objects = tuple(objects)
        self.sample_rate = int(sample_rate)
        self.listeners = tuple(listeners or ())
        self.cache = cache or PairPlanCache()
        self.seed = int(seed)
        self.energy = FrictionEnergyLedger()
        self.gate_states = {}
        self.audits = deque(maxlen=64)
        self._last_window = None
        self._sample_origin = 0

    def render_window(self, window, chunks, pcm):
        """Consume one ContactWindow and commit only its core PCM once."""
        self._validate_window(window, pcm)
        self._sample_origin = int(getattr(window, "absolute_start_sample", 0))
        for chunk in chunks:
            self.render_chunk(chunk, pcm)
        self._last_window = int(window.chunk_index)
        return pcm

    def render_chunk(self, chunk, pcm):
        """Render one canonical pair chunk into absolute PCM coordinates."""
        start, stop = int(chunk.start_sample), int(chunk.stop_sample)
        if stop <= start or stop > len(pcm) or start < 0:
            raise ValueError("Friction chunk lies outside the PCM sink")
        evidence = aggregate_pair(chunk)
        tracks = row_tracks(chunk, start, stop, self.sample_rate)
        mode = pair_mode(evidence)
        key = (evidence.member_a, evidence.member_b)
        mask = activity_mask(
            tracks, grip_no_slip=_grip_no_slip(chunk, mode),
            release_samples=round(RELEASE_S * self.sample_rate),
            state=self.gate_states.setdefault(key, {}))
        self._audit_activity(chunk, evidence, tracks, mask)
        if not np.any(mask & (tracks["P"] > 0.0)):
            return pcm
        pressure = self._pressure(chunk, evidence, tracks, mask)
        self._commit(pcm, start, pressure, evidence)
        return pcm

    def _pressure(self, chunk, evidence, tracks, mask):
        geom_a, geom_b = geometry_dicts(self.objects, evidence)
        plan = self.cache.get_or_compile(
            (evidence.member_a, evidence.member_b),
            geom_a, geom_b, evidence.normal_load_n)
        texture = self._texture(chunk, plan, evidence, tracks, mask)
        pressure = SURFACE_PRESSURE * np.sqrt(tracks["P"]) * texture
        pressure[~mask] = 0.0
        return pressure

    def _texture(self, chunk, plan, evidence, tracks, mask):
        start, stop = chunk.start_sample, chunk.stop_sample
        seed = source_seed(chunk.source_id, chunk.segment_id) ^ self.seed
        stations = self.cache.facet(
            ("stations", seed), lambda: station_noise(seed))
        texture = texture_window(
            seed, start, stop, _cutoff(plan, evidence, tracks),
            self.sample_rate, pad=_CONTEXT, stations=stations)
        texture *= grain_modulation(
            seed ^ 0xD1B54A32D192ED03, start, len(texture),
            float(plan.grain_depth), bool(plan.strip))
        texture = asperity_modulation(texture)
        powered = tracks["P"] * mask
        norm = math.sqrt(float(np.sum(powered))
                         / max(float(np.sum(texture * texture * powered)),
                               1.e-30))
        return texture * norm

    def _commit(self, pcm, start, pressure, evidence):
        listeners = self.listeners or _listener_tuple()
        if not listeners:
            pcm[start:start + len(pressure), 0] += pressure
            return
        for channel, listener in enumerate(listeners):
            self._commit_channel(pcm, start, pressure, evidence, channel,
                                 listener)

    def _commit_channel(self, pcm, start, pressure, evidence, channel,
                        listener):
        phased = microphone_phase(pressure, start, evidence.position_world_m,
                                  listener, self.sample_rate,
                                  origin_sample=self._sample_origin)
        pcm[start:start + len(phased), channel] += phased

    def _audit_activity(self, chunk, evidence, tracks, mask):
        zero_forced = int(np.sum((tracks["P"] == 0.0)
                                 & (np.linalg.norm(tracks["F"], axis=1) > 0.0)))
        entry = self.energy.entry(evidence.pair, chunk.source_id,
                                  chunk.segment_id)
        captured = float(np.sum(tracks["P"] * mask)) / self.sample_rate
        allowance = chunk.energy_j
        active = bool(np.any(mask & (tracks["P"] > 0.0)))
        starts_run = active and not self.gate_states[
            (evidence.member_a, evidence.member_b)].get("previous_active",
                                                        False)
        entry.add(captured, SURFACE_ETA * captured, zero_forced,
                  int(np.sum(~mask)), allowance, active, starts_run)
        self.gate_states[
            (evidence.member_a, evidence.member_b)]["previous_active"] = active
        self.audits.append({
            "chunk": chunk.identity, "geometry": pair_geometry_audit(
                self.objects, evidence), "captured_j": captured,
            "P_eq_0_F_nonzero_samples": zero_forced,
            "held_samples": int(np.sum(~mask)), "active": active,
            "active_runs": int(starts_run)})

    def _validate_window(self, window, pcm):
        self._validate_pcm(pcm)
        expected = self._expected_channels()
        if pcm.shape[1] != expected:
            raise ValueError("PCM channel count does not match microphones")
        if int(window.stop_sample) > len(pcm):
            raise ValueError("ContactWindow exceeds PCM sink")

    def _validate_pcm(self, pcm):
        if pcm.ndim != 2 or pcm.shape[1] < 1:
            raise ValueError("PCM sink must be samples by channels")

    def _expected_channels(self):
        return len(self.listeners or _listener_tuple()) or 1

    def seek(self, sample):
        """Discard only causal gate state; texture remains absolute-station."""
        if sample < 0:
            raise ValueError("Seek sample must be non-negative")
        self.gate_states.clear()
        self._last_window = None
        return sample

    def stop(self):
        self.gate_states.clear()
        self._last_window = None

    @property
    def meta(self):
        return {"cache": self.cache.stats(), "energy": self.energy.audit(),
                "audits": tuple(self.audits), "last_window": self._last_window}


def _cutoff(plan, evidence, tracks):
    nominal = max(float(np.median(tracks["N"])), 1.e-12)
    load = max(float(evidence.normal_load_n), 1.e-12)
    ratio = min(4.0, max(0.25, math.sqrt(load / nominal)))
    return max(20.0, float(plan.cutoff_hz) * ratio)


def _grip_no_slip(chunk, mode):
    if mode == "finger_specimen":
        return any(bool(getattr(row, "grip_no_slip", False))
                   for row in chunk.rows)
    return False


def _listener_tuple():
    listener = active_listener.get()
    return () if listener is None else (listener,)


class StatisticalFrictionSink:
    """PCM-per-window sink implementing the friction stream sink contract."""
    def __init__(self, renderer, pcm):
        self.renderer = renderer
        self.pcm = pcm
        self.chunks_written = 0

    def write_chunk(self, chunk):
        self.renderer.render_chunk(chunk, self.pcm)
        self.chunks_written += 1
        return self.pcm

    def write_window(self, window, chunks):
        self.renderer.render_window(window, chunks, self.pcm)
        return self.pcm
