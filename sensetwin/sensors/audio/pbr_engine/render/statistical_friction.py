"""Bounded member-pair statistical sliding surface source renderer."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import deque
import math
import numpy as np

from ..core.constants import AIR_IMPEDANCE
from ..core.friction_stream import aggregate_pair
from .listener import active_listener
from .statistical_friction_activity import (
    N_ON, P_ON, RELEASE_S, V_ON, activity_mask, hold_excitation,
    hold_pressure, pair_mode, position_track, row_tracks,
)
from .statistical_friction_commit import commit_pressure
from .statistical_friction_energy import (
    FrictionEnergyLedger, texture_pressure_per_sqrt_w,
)
from .statistical_friction_geometry import (
    geometry_audit, geometry_dicts, pair_geometry_audit,
)
from .statistical_friction_plans import PairPlanCache, measured_contact_mu
from .statistical_friction_texture import (
    bounded_texture_window, source_seed, station_noise,
)
from .statistical_friction_transition import ContactStateMixer
from .statistical_friction_mix import (
    membership, render_contact_states, source_groups,
)

_CONTEXT = 96000
_PRESSURE_HISTORY = 2048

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
        self.mixer = ContactStateMixer(sample_rate=sample_rate)

    def render_window(self, window, chunks, pcm):
        """Consume one ContactWindow and commit only its core PCM once."""
        self._validate_window(window, pcm)
        self._sample_origin = int(getattr(window, "absolute_start_sample", 0))
        chunks = tuple(chunks)
        if len(chunks) > 1:
            self._render_contact_states(window, chunks, pcm)
        else:
            for chunk in chunks:
                self.render_chunk(chunk, pcm)
            self._plan_window_membership(chunks, window, len(pcm))
        self._last_window = int(window.chunk_index)
        return pcm

    def _plan_window_membership(self, chunks, window, sample_count):
        if not chunks:
            return
        active, onsets, durations, power = membership(
            source_groups(chunks), window, self.sample_rate)
        self.mixer.plan(active, onsets, durations, sample_count,
                        getattr(window, "absolute_start_sample", 0), power)

    def _render_contact_states(self, window, chunks, pcm):
        render_contact_states(self, window, source_groups(chunks), pcm)

    def render_chunk(self, chunk, pcm):
        """Render one canonical pair chunk into absolute PCM coordinates."""
        start, stop = _chunk_bounds(chunk, pcm)
        evidence = aggregate_pair(chunk)
        tracks = row_tracks(chunk, start, stop, self.sample_rate)
        evidence = _window_independent_evidence(evidence, chunk)
        positions = position_track(chunk, start, stop, self.sample_rate)
        mode = pair_mode(evidence)
        key = (evidence.member_a, evidence.member_b)
        mask = activity_mask(
            tracks, grip_no_slip=_grip_no_slip(chunk, mode),
            release_samples=round(RELEASE_S * self.sample_rate),
            state=self.gate_states.setdefault(key, {}))
        on = _activity_on(tracks)
        excitation, _ = hold_excitation(
            tracks, mask, on, self.gate_states[key])
        pressure, held, plan = self._pressure(
            chunk, evidence, excitation, mask, on, self.gate_states[key])
        entry = self.energy.entry(evidence.pair, chunk.source_id,
                                  chunk.segment_id, plan)
        entry.fund(chunk.energy_j)
        texture_j = commit_pressure(
            pcm, start, pressure, positions, self._listeners(),
            self.gate_states[key], self.sample_rate, self._sample_origin,
            entry)
        self._audit_activity(
            chunk, evidence, tracks, mask, pressure, held, texture_j, entry)
        self._remember_pressure(key, start, pressure, positions)
        return pcm
    def _pressure(self, chunk, evidence, tracks, mask, on, state):
        geom_a, geom_b = geometry_dicts(self.objects, evidence)
        plan = self.cache.get_or_compile(
            (evidence.member_a, evidence.member_b),
            geom_a, geom_b, evidence.normal_load_n,
            measured_contact_mu(tracks, mask))
        texture = self._texture(chunk, plan)
        pressure = (texture_pressure_per_sqrt_w(plan)
                    * np.sqrt(tracks["P"]) * texture)
        pressure[~mask] = 0.0
        pressure, held = hold_pressure(pressure, mask, on, state)
        return pressure, held, plan
    def _texture(self, chunk, plan):
        origin = self._sample_origin
        start = chunk.start_sample + origin
        stop = chunk.stop_sample + origin
        seed = source_seed(chunk.source_id, "contact") ^ self.seed
        stations = self.cache.facet(
            ("stations", seed), lambda: station_noise(seed))
        cutoff = max(20.0, float(plan.cutoff_hz))
        return bounded_texture_window(
            seed, start, stop, cutoff, self.sample_rate, pad=_CONTEXT,
            stations=stations, grain_depth=float(plan.grain_depth),
            available=bool(plan.strip))
    def _remember_pressure(self, key, start, pressure, positions):
        state = self.gate_states[key]
        previous = state.get("pressure_history", np.empty(0))
        previous_positions = state.get(
            "position_history", np.empty((0, 3)))
        if state.get("pressure_stop") != start + self._sample_origin:
            previous = np.empty(0)
            previous_positions = np.empty((0, 3))
        values = np.concatenate((previous, pressure))[-_PRESSURE_HISTORY:]
        sources = np.concatenate(
            (previous_positions, positions))[-_PRESSURE_HISTORY:]
        state.update(pressure_history=values.copy(),
                     position_history=sources.copy(),
                     pressure_stop=start + self._sample_origin + len(pressure))
    def _listeners(self):
        return self.listeners or _listener_tuple()

    def _audit_activity(self, chunk, evidence, tracks, mask, pressure, held,
                        texture_j, entry):
        zero_forced = _zero_forced(tracks)
        captured = float(np.sum(tracks["P"] * mask)) / self.sample_rate
        allowance = chunk.energy_j
        active = bool(np.any(mask & (tracks["P"] > 0.0)))
        state = self.gate_states[(evidence.member_a, evidence.member_b)]
        absolute_start = chunk.start_sample + self._sample_origin
        starts_run = _starts_run(state, absolute_start, active)
        release_j = (4.0 * math.pi * float(np.sum(pressure[held] ** 2))
                     / (AIR_IMPEDANCE * self.sample_rate))
        entry.add(captured, texture_j, zero_forced,
                  int(np.sum(~mask)), allowance, active, starts_run)
        absolute_stop = chunk.stop_sample + self._sample_origin
        state.update(previous_active=active, previous_stop=absolute_stop)
        self.audits.append({
            "chunk": chunk.identity, "geometry": pair_geometry_audit(
                self.objects, evidence), "captured_j": captured,
            "P_eq_0_F_nonzero_samples": zero_forced,
            "held_samples": int(np.sum(~mask)), "active": active,
            "released_samples": int(np.sum(held)),
            "released_energy_j": release_j,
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
        self.mixer = ContactStateMixer(sample_rate=self.sample_rate)
        return sample
    def stop(self):
        self.gate_states.clear()
        self._last_window = None
        self.mixer = ContactStateMixer(sample_rate=self.sample_rate)
    @property
    def meta(self):
        return {"cache": self.cache.stats(), "energy": self.energy.audit(),
                "contact_transition": {
                    "count": self.mixer.transition_count,
                    "last": self.mixer.last_transition},
                "audits": tuple(self.audits), "last_window": self._last_window}

def _chunk_bounds(chunk, pcm):
    start, stop = int(chunk.start_sample), int(chunk.stop_sample)
    if _outside_sink(start, stop, len(pcm)):
        raise ValueError("Friction chunk lies outside the PCM sink")
    return start, stop

def _outside_sink(start, stop, count):
    return start < 0 or stop > count or stop <= start


def _window_independent_evidence(evidence, chunk):
    rows = sorted(chunk.rows, key=lambda row: row.start_s)
    row = next((item for item in rows if item.normal_load_n > 0.0), None)
    if row is None:
        return replace(evidence, normal_load_n=1.e-12)
    return replace(evidence, normal_load_n=float(row.normal_load_n),
                   position_world_m=tuple(row.position_world_m))


def _zero_forced(tracks):
    forced = np.linalg.norm(tracks["F"], axis=1) > 0.0
    return int(np.sum((tracks["P"] == 0.0) & forced))


def _starts_run(state, start, active):
    if not active:
        return False
    if not state.get("previous_active", False):
        return True
    return start != state.get("previous_stop")


def _activity_on(tracks):
    return ((tracks["P"] >= P_ON) & (tracks["N"] >= N_ON)
            & (tracks["v"] >= V_ON))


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
