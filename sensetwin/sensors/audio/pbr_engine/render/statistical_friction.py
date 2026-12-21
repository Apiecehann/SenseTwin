"""Bounded additive statistical friction source renderer."""
from __future__ import annotations

from collections import deque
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
from .statistical_friction_commit import (
    PendingArrivals, commit_pressure, emissions,
)
from .statistical_friction_energy import (
    FrictionEnergyLedger, TextureEnergy, acoustic_input, texture_efficiency,
    texture_pressure_per_sqrt_w,
)
from .statistical_friction_geometry import geometry_dicts, pair_geometry_audit
from .statistical_friction_mix import (
    contact_groups, contact_runs, slice_tracks,
)
from .statistical_friction_plans import PairPlanCache, measured_contact_mu
from .statistical_friction_sink import StatisticalFrictionSink
from .statistical_friction_texture import source_seed, texture_window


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
        self._pending = PendingArrivals()
        self._last_window = None
        self._sample_origin = 0

    def render_window(self, window, chunks, pcm):
        """Render only the window's owned core; every fragment is additive."""
        self._validate_window(window, pcm)
        self._sample_origin = int(getattr(window, "absolute_start_sample", 0))
        chunks = tuple(chunks)
        if not all(_inside_core(chunk, window) for chunk in chunks):
            raise ValueError("Friction chunk exceeds owned window core")
        core = pcm[:window.stop_sample]
        self._pending.drain(core, window.start_sample, self._sample_origin,
                            self._listeners(), self.sample_rate, self.energy)
        for chunk in chunks:
            self._render_chunk(chunk, core, self._pending)
        self.energy.end_window()
        self._last_window = int(window.chunk_index)
        return pcm

    def render_chunk(self, chunk, pcm):
        """Render each stable contact lifecycle in one canonical pair chunk."""
        self._validate_pcm(pcm)
        self._sample_origin = 0
        return self._render_chunk(chunk, pcm, None)

    def _render_chunk(self, chunk, pcm, pending):
        start, stop = _chunk_bounds(chunk, pcm)
        aggregate_pair(chunk)
        rows = tuple(row_from_contact(row) for row in chunk.rows)
        for group in contact_groups(rows).values():
            for part in statistical_groups(self.objects, tuple(group)):
                self._render_contact(chunk, part, start, stop, pcm, pending)
        return pcm

    def _render_contact(self, chunk, rows, start, stop, pcm, pending):
        first = rows[0]
        contact = FrictionChunk(
            first.source_id, first.segment_id, chunk.chunk_index,
            first.member_a, first.member_b, start, stop, rows)
        evidence = aggregate_pair(contact)
        tracks = row_tracks(contact, start, stop, self.sample_rate)
        geom_a, geom_b = geometry_dicts(self.objects, evidence)
        if not np.any(activity_mask(tracks)):
            self._record(
                contact, evidence, tracks, TextureEnergy(),
                {"self_j": 0.0, "cross_j": 0.0, "total_j": 0.0},
                None, start, stop)
            return
        key = _geometry_key(evidence)
        plan = self._plan(key, geom_a, geom_b, tracks)
        entry = self.energy.entry(
            evidence.pair, first.source_id, first.segment_id, plan,
            (evidence.port_a, evidence.port_b))
        if not entry.owns(start + self._sample_origin,
                          stop + self._sample_origin):
            return
        energy, pressure = self._fragments(
            contact, evidence, tracks, key, geom_a, geom_b, start, entry)
        listener = self._receive(contact, tracks, entry, pressure, pcm,
                                 pending)
        self._record(contact, evidence, tracks, energy,
                     listener, entry, start, stop)

    def _plan(self, key, geom_a, geom_b, tracks):
        active = activity_mask(tracks)
        index = int(np.flatnonzero(active)[0]) if np.any(active) else 0
        load = float(tracks["N"][index])
        mu = measured_contact_mu(tracks, active)
        return self.cache.get_or_compile(key, geom_a, geom_b, load, mu)

    def _fragments(self, contact, evidence, tracks, key, geom_a, geom_b,
                   start, entry):
        energy = TextureEnergy()
        mask = activity_mask(tracks)
        pressure = np.zeros(len(mask))
        for first, stop, absolute in contact_runs(
                tracks, start, self.sample_rate):
            if not mask[first]:
                continue
            plan = self._plan(key, geom_a, geom_b, slice_tracks(
                tracks, first, stop))
            power = tracks["P"][first:stop]
            amplitude = texture_pressure_per_sqrt_w(plan)
            texture = _fragment_texture(
                self, contact, evidence, plan, tracks, absolute, first, stop)
            incident = acoustic_input(
                texture, power, amplitude, self.sample_rate)
            pressure[first:stop] = _source_pressure(texture, power, amplitude)
            energy.measure(incident, pressure[first:stop], power,
                           self.sample_rate)
            work = float(np.sum(power)) / self.sample_rate
            energy.expected_j += texture_efficiency(plan) * work
        self.energy.update_plan(entry, plan)
        return energy, pressure

    def _receive(self, contact, tracks, entry, pressure, pcm, pending):
        start, stop = contact.start_sample, contact.stop_sample
        absolute = start + self._sample_origin
        key = _entry_key(entry)
        listeners = self._listeners()
        if listeners:
            positions = position_track(contact, start, stop, self.sample_rate)
            packets = tuple(emissions(absolute, pressure, positions,
                                      activity_mask(tracks)))
            values, future = commit_pressure(
                pcm[start:], absolute, packets, listeners, self.sample_rate)
            if pending is not None:
                pending.retain(key, absolute + len(values), future)
        else:
            values = pressure[:, None]
            pcm[start:stop] += values
        return self.energy.listener_energy(
            key, values, self.sample_rate, absolute, absolute + len(pressure))

    def _record(self, contact, evidence, tracks, energy,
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
            entry.add(captured, energy, _zero_forced(tracks), allowance,
                      active, starts_run, listener)
            entry.covered_stop = absolute_stop
            entry.previous_active = active
            entry.previous_stop = absolute_stop
        self.audits.append({
            "chunk": contact.identity, "geometry": pair_geometry_audit(
                self.objects, evidence), "captured_j": captured,
            "P_eq_0_F_nonzero_samples": _zero_forced(tracks),
            "active": active, "active_runs": int(starts_run),
            "source_radiated_j": energy.radiated_j, **energy.audit(),
            "listener_diagnostic": listener})

    def _listeners(self):
        return self.listeners or _listener_tuple()

    def _validate_window(self, window, pcm):
        self._validate_pcm(pcm)
        _validate_bounds(window.start_sample, window.stop_sample, len(pcm))
        origin = int(getattr(window, "absolute_start_sample", 0))
        if origin < 0:
            raise ValueError("Absolute window origin must be non-negative")

    def _validate_pcm(self, pcm):
        if pcm.ndim != 2 or pcm.shape[1] < 1:
            raise ValueError("PCM sink must be samples by channels")
        if pcm.shape[1] != max(1, len(self._listeners())):
            raise ValueError("PCM channel count does not match microphones")

    def seek(self, sample):
        """Discard transient bookkeeping; source realization stays absolute."""
        if sample < 0:
            raise ValueError("Seek sample must be non-negative")
        self.stop()
        return sample

    def stop(self):
        self._last_window = None
        self.energy.end_window()
        self._pending = PendingArrivals()

    @property
    def meta(self):
        return {"cache": self.cache.stats(), "energy": self.energy.audit(),
                "audits": tuple(self.audits), "last_window": self._last_window}


def _fragment_texture(renderer, contact, evidence, plan, tracks, start,
                      first, stop):
    seed = source_seed(
        contact.source_id, contact.segment_id, evidence.member_a,
        evidence.member_b, evidence.port_a, evidence.port_b) ^ renderer.seed
    cutoff = _texture_cutoff(plan, tracks["cutoff"][first])
    origin = renderer._sample_origin
    return texture_window(
        seed, start + origin, start + origin + stop - first,
        cutoff, renderer.sample_rate)


def _source_pressure(texture, power, amplitude):
    """One signed pressure run at constant measured power."""
    return amplitude * math.sqrt(float(power[0])) * texture


def _texture_cutoff(plan, cutoff=0.0):
    """Spatial correlation sets the band; measured slip sets sqrt(P)."""
    return max(20.0, min(float(plan.cutoff_hz), cutoff or np.inf))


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
