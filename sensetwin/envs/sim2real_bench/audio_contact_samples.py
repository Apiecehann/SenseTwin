"""Canonical Bench contact-pair sampling for contact-derived audio."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np

from sensetwin.envs.sim2real_bench.audio_impact import (
    ContactImpactDetector,
)
from sensetwin.envs.sim2real_bench.audio_contact_history import (
    ApproachHistory,
    unit as _unit,
)
from sensetwin.envs.sim2real_bench.audio_activity import (
    pair_sample as _pair_sample,
)
from sensetwin.envs.sim2real_bench.collector_entities import (
    array_values,
    contact_arrays,
    contact_pair_specs,
    contact_world_rows,
    index_values,
    valid_body_state,
)
from .audio_contact_geometry import _canonical_contact, _world_point


class ContactAudioObserver:
    """Observe configured entity pairs without task-specific semantics."""

    strict = False
    record = None

    def __init__(self, manager: Any, pairs: Iterable, num_envs: int = 1):
        self.manager = manager
        self.num_envs = int(num_envs)
        self.model = manager.get_model()
        self.labels = tuple(str(label) for label in self.model.shape_label)
        self.body = index_values(self.model.shape_body)
        self.world = index_values(self.model.shape_world)
        self.com = array_values(getattr(self.model, "body_com", None))
        self.specs = contact_pair_specs(pairs, self.labels)
        self.detector_type = ContactImpactDetector
        self.detectors: dict[tuple[int, str], Any] = {}
        self.events = {world: [] for world in range(self.num_envs)}
        self.friction = {world: [] for world in range(self.num_envs)}
        self.activities = np.zeros(self.num_envs, dtype=np.float64)
        self.pre_step: tuple[np.ndarray, np.ndarray] | None = None
        self.history = ApproachHistory()
        self.solved = {}
        self._baseline_times: dict[int, float] = {}

    def reset(self, env_ids: Iterable[int] | None = None) -> None:
        worlds = set(range(self.num_envs) if env_ids is None else env_ids)
        for world in worlds:
            self._reset_world(int(world))
        self.pre_step = None

    def _reset_world(self, world: int) -> None:
        self.detectors = {
            key: value for key, value in self.detectors.items()
            if key[0] != world
        }
        self.events[world].clear()
        self.friction[world].clear()
        self.activities[world] = 0.0
        self.history.reset(int(world))
        self.solved.pop(world, None)
        self._baseline_times.pop(world, None)

    def capture_pre_step(self) -> None:
        """Freeze public body transforms and COM twists before physics."""
        try:
            state = self.manager.get_state_0()
            poses = array_values(getattr(state, "body_q", None))
            twists = array_values(getattr(state, "body_qd", None))
            self.pre_step = valid_body_state(poses, twists)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            self.pre_step = None

    def sample(self, time_s: float, world: int | None = None) -> None:
        """Sample current contacts using only frozen pre-step motion."""
        contacts = self._contacts()
        if contacts is None:
            return
        self.observe(float(time_s), contacts, world)

    def _contacts(self):
        if self.strict:
            return contact_arrays(self.manager, strict=True)
        if self._ready():
            return contact_arrays(self.manager)
        return None

    def observe(self, time_s, contacts, world):
        if self.strict:
            self._validate_motion()
        if self.record is not None:
            self.record(time_s, self.pre_step, contacts)
        self._sample_all(time_s, contacts, world)

    def _validate_motion(self):
        if not self._ready():
            raise RuntimeError("missing Bench pre-step motion or COM")
        if not all(np.isfinite(x).all() for x in (*self.pre_step, self.com)):
            raise ValueError("nonfinite Bench pre-step motion or COM")

    def _sample_all(self, time_s, contacts, world) -> None:
        worlds = range(self.num_envs) if world is None else (int(world),)
        for env_id in worlds:
            self._sample_world(env_id, time_s, contacts)

    def _ready(self) -> bool:
        return (self.pre_step is not None and self.com is not None
                and self.com.shape == (len(self.pre_step[0]), 3))

    def drain(self, env_id: int = 0) -> tuple[list[Any], float]:
        """Return and clear one world's current control-step outputs."""
        world = int(env_id)
        events = self.events[world]
        self.events[world] = []
        activity = float(self.activities[world])
        self.activities[world] = 0.0
        return events, activity

    def _sample_world(self, world: int, time_s: float, contacts: dict):
        rows = contact_world_rows(world, contacts, self.world)
        poses, twists = self.pre_step
        initial = world not in self._baseline_times
        self._baseline_times.setdefault(world, time_s)
        if not initial:
            self.history.record(world, time_s, poses, twists)
        for name, (first, second) in self.specs.items():
            aggregate = _aggregate_pair(
                rows, first, second, self.body, poses, twists, self.com,
                contacts, self.history, world, name, time_s,
            )
            values, point = aggregate or ((0.0,) * 4, None)
            self._observe_pair(
                world, name, values, time_s, initial, point,
            )

    def _observe_pair(self, world, name, values, time_s, first, point):
        load, closing, slip, rolling = values
        sample = _pair_sample(
            name, load, time_s, closing, slip, rolling, first,
        )
        if sample is None:
            return
        key = (world, name)
        detector = self._detector(key)
        impact = detector.observe(sample)
        if impact is not None:
            self.events[world].append(replace(impact, position_m=point))
        self.activities[world] = max(
            self.activities[world], float(detector.activity(sample)),
        )

    def _detector(self, key):
        detector = self.detectors.get(key)
        if detector is None:
            detector = self.detector_type()
            self.detectors[key] = detector
        return detector


def _aggregate_pair(rows, first, second, body, poses, twists, com, contacts,
                    history, world, name, time_s):
    weighted = np.zeros(14)
    unweighted = np.zeros(14)
    contacts = [_canonical_contact(
        row, first, second, body, poses, twists, com, contacts,
    ) for row in rows]
    valid = list(filter(None, contacts))
    aggregate = _aggregate_contacts(valid, weighted, unweighted)
    if aggregate is None:
        history.observe_pair(world, name, time_s, False)
        return None
    positive = aggregate[0] > 0.0
    onset = history.pair_onset(world, name, positive)
    if onset:
        _apply_approach_history(valid, history, world, name, time_s, com)
        aggregate = _aggregate_contacts(valid, weighted, unweighted)
    history.observe_pair(world, name, time_s, positive)
    return aggregate, _midpoint(weighted)


def _midpoint(weighted):
    if weighted[9] > 0:
        return tuple((weighted[3:6] + weighted[6:9]) / (2 * weighted[9]))
    return None


def _aggregate_contacts(valid, weighted, unweighted):
    weighted.fill(0.0)
    unweighted.fill(0.0)
    for contact in valid:
        _accumulate_contact(contact, weighted, unweighted)
    return _weighted_geometry(weighted, unweighted, len(valid))


def _apply_approach_history(valid, history, world, name, time_s, com):
    for index, contact in enumerate(valid):
        if contact[3] <= 0.0:
            continue
        peak = history.peak_closing(
            world, name, time_s, *contact[:3], *contact[6:8], com,
        )
        valid[index] = (*contact[:4], max(contact[4], peak), *contact[5:])


def _accumulate_contact(contact, weighted, unweighted) -> None:
    point_a, point_b, normal, load, closing, slip = contact[:6]
    rolling = contact[8]
    weighted[:3] += load * normal
    weighted[3:6] += load * point_a
    weighted[6:9] += load * point_b
    weighted[9] += load
    weighted[11] += load * rolling
    weighted[12:14] += load * np.asarray((closing, slip))
    unweighted[:3] += normal
    unweighted[3:6] += point_a
    unweighted[6:9] += point_b
    unweighted[11] += rolling
    unweighted[12:14] += (closing, slip)


def _weighted_geometry(weighted, unweighted, count):
    if count == 0:
        return None
    load = weighted[9]
    source, scale = _weight_source(weighted, unweighted, count, load)
    normal = _unit(source[:3] / scale)
    if normal is None:
        return None
    return load, source[12] / scale, source[13] / scale, source[11] / scale


def _weight_source(weighted, unweighted, count, load):
    if load > 0.0:
        return weighted, load
    return unweighted, float(count)
