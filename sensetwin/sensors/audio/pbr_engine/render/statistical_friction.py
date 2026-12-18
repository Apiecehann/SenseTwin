"""Bounded additive statistical friction source renderer."""
from __future__ import annotations

from collections import OrderedDict, deque
import math
import numpy as np

from ..core.friction_stream import (
    FrictionChunk, aggregate_pair, row_from_contact,
)
from .friction_motion import statistical_groups
from .listener import active_listener
from .statistical_friction_activity import (
    activity_mask, position_track, row_tracks,
)
from .statistical_friction_commit import commit_pressure, validate_propagation
from .statistical_friction_energy import (
    FrictionEnergyLedger, texture_efficiency, texture_pressure_per_sqrt_w,
)
from .statistical_friction_geometry import geometry_dicts, pair_geometry_audit
from .statistical_friction_mix import (
    contact_groups, contact_key, contact_runs, slice_tracks,
)
from .statistical_friction_plans import PairPlanCache, measured_contact_mu
from .statistical_friction_sink import StatisticalFrictionSink
from .statistical_friction_texture import (
    RETARDED_CONTEXT as _CONTEXT, source_seed, texture_window,
)


def friction_window_parameters(fmin_hz, rt60_s):
    """Resolve the fixed core/pre-roll/tail window from decay evidence."""
    pre_roll = min(2.0, max(0.5, 8.0 / max(float(fmin_hz), 1.e-12)))
    tail = min(4.0, 2.0 * max(float(rt60_s), 0.0))
    return {"core_s": 0.5, "pre_roll_s": pre_roll, "tail_s": tail}


class StatisticalFrictionRenderer:
    """Render measured contact fragments into additive absolute PCM."""

    def __init__(self, objects, *, sample_rate=48000, listeners=None,
                 cache=None, seed=0):
        self.objects = tuple(objects)
        self.sample_rate = int(sample_rate)
        self.listeners = tuple(listeners or ())
        self.cache = cache or PairPlanCache()
        self.seed = int(seed)
        self.energy = FrictionEnergyLedger()
        self.audits = deque(maxlen=64)
        self._position_history = OrderedDict()
        self._last_window = None
        self._sample_origin = 0

    def render_window(self, window, chunks, pcm):
        """Render only the window's owned core; every fragment is additive."""
        self._validate_window(window, pcm)
        self._sample_origin = int(getattr(window, "absolute_start_sample", 0))
        chunks = tuple(chunks)
        for chunk in chunks:
            if not _inside_core(chunk, window):
                raise ValueError("Friction chunk exceeds owned window core")
            self.render_chunk(chunk, pcm)
        self._last_window = int(window.chunk_index)
        return pcm

    def render_chunk(self, chunk, pcm):
        """Render each stable contact lifecycle in one canonical pair chunk."""
        start, stop = _chunk_bounds(chunk, pcm)
        aggregate_pair(chunk)
        rows = tuple(row_from_contact(row) for row in chunk.rows)
        for group in contact_groups(rows).values():
            for part in statistical_groups(self.objects, tuple(group)):
                self._render_contact(chunk, part, start, stop, pcm)
        return pcm

    def _render_contact(self, chunk, rows, start, stop, pcm):
        first = rows[0]
        contact = FrictionChunk(
            first.source_id, first.segment_id, chunk.chunk_index,
            first.member_a, first.member_b, start, stop, rows)
        evidence = aggregate_pair(contact)
        tracks = row_tracks(contact, start, stop, self.sample_rate)
        geom_a, geom_b = geometry_dicts(self.objects, evidence)
        if not np.any(activity_mask(tracks)):
            self._record(
                contact, evidence, tracks, None, 0.0,
                {"self_j": 0.0, "cross_j": 0.0, "total_j": 0.0},
                None, start, stop)
            return
        key = _geometry_key(evidence)
        plan = self._plan(key, geom_a, geom_b, tracks)
        entry = self.energy.entry(
            evidence.pair, first.source_id, first.segment_id, plan,
            (evidence.port_a, evidence.port_b))
        if not entry.claim(start + self._sample_origin,
                           stop + self._sample_origin):
            return
        pressure, source_j, listener = self._fragments(
            contact, evidence, tracks, key, geom_a, geom_b, start, pcm, entry)
        self._record(contact, evidence, tracks, pressure, source_j,
                     listener, entry, start, stop)
        self._remember_positions(contact, start, stop)

    def _plan(self, key, geom_a, geom_b, tracks):
        active = activity_mask(tracks)
        index = int(np.flatnonzero(active)[0]) if np.any(active) else 0
        load = float(tracks["N"][index])
        mu = measured_contact_mu(tracks, active)
        return self.cache.get_or_compile(key, geom_a, geom_b, load, mu)

    def _fragments(self, contact, evidence, tracks, key, geom_a, geom_b,
                   start, pcm, entry):
        validate_propagation(contact, start, len(tracks["P"]),
                             self._listeners(), self.sample_rate,
                             self._sample_origin)
        pressure = np.zeros(len(tracks["P"]))
        source_j = 0.0
        listener = {"self_j": 0.0, "cross_j": 0.0, "total_j": 0.0}
        mask = activity_mask(tracks)
        cursor = 0
        for first, stop, absolute in contact_runs(
                tracks, start, self.sample_rate):
            if not mask[first]:
                continue
            self._listen(entry, listener, np.zeros(
                (first - cursor, pcm.shape[1])))
            plan = self._plan(key, geom_a, geom_b, slice_tracks(
                tracks, first, stop))
            self.energy.update_plan(entry, plan)
            work = float(np.sum(tracks["P"][first:stop])) / self.sample_rate
            amplitude = texture_pressure_per_sqrt_w(plan)
            eta = texture_efficiency(plan)
            entry.fund(work, eta)
            values = _fragment_texture(
                self, contact, evidence, plan, tracks, absolute, first,
                stop, amplitude)
            pressure[first:stop] = values[_CONTEXT:]
            core = commit_pressure(
                pcm, absolute, values, _context_positions(
                    contact, absolute - _CONTEXT,
                    absolute + stop - first, self.sample_rate, self),
                self._listeners(),
                self.sample_rate, self._sample_origin, _CONTEXT)
            self._listen(entry, listener, core)
            source_j += eta * work
            cursor = stop
        self._listen(entry, listener, np.zeros(
            (len(tracks["P"]) - cursor, pcm.shape[1])))
        return pressure, source_j, listener

    def _listen(self, entry, listener, values):
        if not len(values):
            return
        measured = self.energy.listener_energy(
            _entry_key(entry), values, self.sample_rate)
        listener["self_j"] += measured["self_j"]
        listener["cross_j"] += measured["cross_j"]
        listener["total_j"] = measured["total_j"]

    def _record(self, contact, evidence, tracks, pressure, source_j,
                 listener, entry, start, stop):
        mask = activity_mask(tracks)
        active = bool(np.any(mask))
        if entry is None:
            captured = allowance = 0.0
            starts_run = False
        else:
            captured = float(np.sum(tracks["P"] * mask)) / self.sample_rate
            allowance = float(np.sum(tracks["P"])) / self.sample_rate
            absolute_start = start + self._sample_origin
            absolute_stop = stop + self._sample_origin
            starts_run = active and not (
                entry.previous_active
                and entry.previous_stop == absolute_start)
            entry.add(captured, source_j, _zero_forced(tracks), allowance,
                      active, starts_run, listener)
            entry.previous_active = active
            entry.previous_stop = absolute_stop
        self.audits.append({
            "chunk": contact.identity, "geometry": pair_geometry_audit(
                self.objects, evidence), "captured_j": captured,
            "P_eq_0_F_nonzero_samples": _zero_forced(tracks),
            "active": active, "active_runs": int(starts_run),
            "source_radiated_j": source_j,
            "listener_diagnostic": listener})

    def _listeners(self):
        return self.listeners or _listener_tuple()

    def _remember_positions(self, contact, start, stop):
        key = contact_key(contact.rows[0])
        values = _context_positions(
            contact, start + self._sample_origin - _CONTEXT,
            stop + self._sample_origin, self.sample_rate, self)
        self._position_history[key] = (
            stop + self._sample_origin, values[-_CONTEXT:].copy())
        self._position_history.move_to_end(key)
        while len(self._position_history) > self.cache.max_pairs:
            self._position_history.popitem(last=False)

    def _validate_window(self, window, pcm):
        self._validate_pcm(pcm)
        expected = len(self.listeners or _listener_tuple()) or 1
        if pcm.shape[1] != expected:
            raise ValueError("PCM channel count does not match microphones")
        _validate_bounds(window.start_sample, window.stop_sample, len(pcm))
        origin = int(getattr(window, "absolute_start_sample", 0))
        if origin < 0:
            raise ValueError("Absolute window origin must be non-negative")

    def _validate_pcm(self, pcm):
        if pcm.ndim != 2 or pcm.shape[1] < 1:
            raise ValueError("PCM sink must be samples by channels")

    def seek(self, sample):
        """Discard transient bookkeeping; source realization stays absolute."""
        if sample < 0:
            raise ValueError("Seek sample must be non-negative")
        self._last_window = None
        return sample

    def stop(self):
        self._last_window = None

    @property
    def meta(self):
        return {"cache": self.cache.stats(), "energy": self.energy.audit(),
                "audits": tuple(self.audits), "last_window": self._last_window}


def _fragment_texture(renderer, contact, evidence, plan, tracks, start,
                      first, stop, amplitude):
    seed = source_seed(
        contact.source_id, contact.segment_id, evidence.member_a,
        evidence.member_b, evidence.port_a, evidence.port_b) ^ renderer.seed
    cutoff = _texture_cutoff(plan, tracks["cutoff"][first])
    origin = renderer._sample_origin
    values = texture_window(
        seed, start + origin - _CONTEXT, start + origin + stop - first,
        cutoff, renderer.sample_rate, pad=_CONTEXT)
    return amplitude * math.sqrt(float(tracks["P"][first])) * values


def _texture_cutoff(plan, cutoff=0.0):
    """Spatial correlation sets the band; measured slip sets sqrt(P)."""
    return max(20.0, min(float(plan.cutoff_hz), cutoff or np.inf))


def _context_positions(contact, start, stop, sample_rate, renderer):
    values = position_track(contact, start, stop, sample_rate)
    key = contact_key(contact.rows[0])
    previous = renderer._position_history.get(key)
    if previous is not None:
        previous_stop, history = previous
        core_start = start + renderer._sample_origin + _CONTEXT
        if previous_stop == core_start:
            count = min(_CONTEXT, len(history))
            values[:count] = history[-count:]
    return values


def _geometry_key(evidence):
    return (evidence.member_a, evidence.member_b,
            evidence.port_a, evidence.port_b)


def _entry_key(entry):
    return (entry.source_id, entry.segment_id, entry.member_a, entry.member_b,
            entry.port_a, entry.port_b)


def _chunk_bounds(chunk, pcm):
    _validate_bounds(chunk.start_sample, chunk.stop_sample, len(pcm))
    return int(chunk.start_sample), int(chunk.stop_sample)


def _validate_bounds(start, stop, count):
    if start < 0 or stop > count or stop <= start:
        raise ValueError("Friction interval must be half-open and inside PCM")


def _inside_core(chunk, window):
    return (chunk.start_sample >= window.start_sample
            and chunk.stop_sample <= window.stop_sample)


def _zero_forced(tracks):
    forced = np.linalg.norm(tracks["F"], axis=1) > 0.0
    return int(np.sum((tracks["P"] == 0.0) & forced))


def _listener_tuple():
    listener = active_listener.get()
    return () if listener is None else (listener,)
