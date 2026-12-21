"""Exclusive pressure routes for detached physical sessions."""

from dataclasses import dataclass
from math import ceil, pi, sqrt

import numpy as np

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from ..core.point_binding import absolute_sample
from ..physics.exterior import real_array, require
from ..physics.room_stream import RoomStream
from . import point_trial, soft_response
from .exterior_field import ExteriorField
from .particle_stream import ParticleStream
from .string_session import StringSession


def _claims(trial):
    return {k for k, _ in (*trial.banks, *trial.contacts)}


@dataclass
class Points:
    receivers: tuple
    previous: point_trial.Verified | None = None

    def __deepcopy__(self, memo):
        # fixed_step reads its detached predecessor and replaces it whole.
        # Retained compiled banks contain immutable mapping proxies.
        return Points(tuple(self.receivers), self.previous)

    def render(self, start, count, records):
        evidence, rows, keys = [], [], set()
        for args in records:
            step = point_trial.fixed_step(*args, previous=self.previous)
            require(step.span.start == start, "point clock")
            require(set(self.receivers) == step.pressure.keys(),
                    "point receivers")
            rows.append(np.stack([step.pressure[m] for m in self.receivers]))
            evidence.append(step.trial)
            keys.update(_claims(step.trial))
            for drives in step.drives.values():
                keys.update(drives)
            self.previous = step
            start = step.span.stop
        return np.hstack(rows).T, tuple(evidence), keys


@dataclass
class Strings:
    session: StringSession

    def render(self, start, count, trajectory):
        block = self.session.render(start, *trajectory)
        return block.pressure_pa, block, set()


class Chain:
    def __init__(self, robot, field: ExteriorField):
        self.robot = robot
        self.field = field

    def render(self, start, count, frames):
        steps = tuple(self.robot.advance(1 / SR, *frame) for frame in frames)
        pressure = [self.field.advance(x.surface_m_s) for x in steps]
        keys = {k for step in steps for k in step.pairs_j}
        keys.add(("robot", self.robot.model.serial))
        return np.stack(pressure), steps, keys


class Particles:
    def __init__(self, stream: ParticleStream, source_m, poses, **room):
        self.stream = stream
        self.source = source_m
        self.poses = tuple(poses)
        self.rooms = [RoomStream(p.position, **room) for p in self.poses]

    def render(self, start, count, record):
        require(self.stream.cursor == start, "particle clock")
        groups, panels = record
        scene = tuple(panels)
        before = self.stream.seen.copy()
        wave, events = self.stream.render(count, groups)
        rows = [room.process(wave, self.source, pose, scene)
                for room, pose in zip(self.rooms, self.poses)]
        keys = {("interval", x) for x in self.stream.seen - before}
        evidence = (self.stream.audit, tuple(events))
        return np.stack(rows).T, evidence, keys


class Patch:
    def __init__(self, scene: soft_response.Scene, distances_m):
        self.scene = scene
        self.radii = real_array(distances_m)
        require(self.radii.ndim == 1, "patch distances")
        require(np.all((0 < self.radii) & (self.radii <= 2 * C_AIR)),
                "unsupported patch range")
        require(len(scene.air.pumps) <= 1, "at most one opening")
        self.pending = {}

    def _emit(self, step, sample, mic, radius):
        scale = sqrt(AIR_IMPEDANCE * SR / (4 * pi))
        direct = sample + ceil(radius * SR / C_AIR)
        self._add(direct, mic, sum(step.waves) * scale / radius)
        for pump, pulse in zip(step.scene.air.pumps, step.pulses):
            delay, pa = pump.arrival(pulse, radius, 0.)
            require(delay <= 2, "unsupported vent range")
            self._add(sample + ceil(delay * SR), mic, pa)

    def _add(self, sample, mic, pa):
        row = self.pending.setdefault(sample, np.zeros_like(self.radii))
        row[mic] += pa
        require(np.isfinite(row[mic]), "patch overflow")

    def render(self, start, count, records):
        require(absolute_sample(self.scene.air.state.time_s) == start,
                "patch clock")
        rows, steps = [], []
        keys = {self.scene.interaction}
        keys.update(("vent", p.opening_id) for p in self.scene.air.pumps)
        for sample, record in enumerate(records, start):
            step = soft_response.step(self.scene, *record)
            require(absolute_sample(step.trial.end_s) == sample + 1,
                    "expected audio-rate patch")
            require(len(step.trial.banks) == 1, "extra patch bank")
            for mic, radius in enumerate(self.radii):
                self._emit(step, sample, mic, radius)
            rows.append(self.pending.pop(sample, np.zeros_like(self.radii)))
            steps.append(step)
            keys.update(_claims(step.trial))
            self.scene = step.scene
        return np.stack(rows), tuple(steps), keys
