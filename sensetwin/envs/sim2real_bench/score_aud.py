"""Select audio evidence by episode, independent of the action source."""

import numpy as np

from .benchmark_scoring import Tracker
from .task_pose import obj_pos


class Scrape(Tracker):
    def __init__(self, c):
        c.scrape_contact_steps = 0
        c.peak_scrape_force_n = 0.
        c.scrape_forces = []
        c.latched_handle_z = None

    def after(self, c):
        force = c.pair_forces.get("blade_plate", 0.)
        c.peak_scrape_force_n = max(c.peak_scrape_force_n, force)
        if force > .06:
            c.scrape_contact_steps += 1
            c.scrape_forces.append(force)
        self._touchdown(c, force)

    def _touchdown(self, c, force):
        if c.latched_handle_z is None and force >= .15:
            height = c.servo.tool_pos()[c.env_id, 2]
            height = float(height - c.scene.env_origins[c.env_id, 2])
            if height <= .105:
                c.latched_handle_z = height - .00072


def _classify(trace):
    if max(trace) > .85:
        return 2
    return int(np.count_nonzero(np.asarray(trace) > .035) >= 4)


class Tin:
    def __init__(self, kind, origin):
        self.kind = kind
        self.origin = origin
        self.previous = None
        self.speed = 0.
        self.direction = 0
        self.outbound = False
        self.extreme = origin[1]
        self.latched = False

    def _loudness(self, c, speed):
        accel = abs(speed - self.speed) / c.dt
        self.speed = speed
        if self.kind == 1:
            return min(.75, 2.4 * speed)
        if all((self.kind == 2, not self.latched, accel > 1.1, speed > .1)):
            self.latched = True
            c.emit(.014, "bead_wall_impact")
            return .98
        return 0.

    def _stroke(self, y, spans):
        delta = y - self.extreme
        self.outbound = all((self.outbound, self.direction * delta >= -.01))
        if self.direction * delta > 0:
            self.extreme = y
        elif all((abs(delta) > .021,
                  np.sign(delta) * (y - self.origin[1]) > .01)):
            spans.append(float(abs(delta)))
            self.direction = np.sign(delta)
            self.outbound = True
            self.extreme = y
            self.latched = False

    def _leave(self, spans):
        # A diagonal transfer can cross the centre line while still
        # over the source. Exclude its unreturned outbound segment.
        if self.previous is None:
            return
        offset = self.previous[1] - self.origin[1]
        if self.outbound and self.direction * offset > .035:
            spans.pop()
        self.previous = None
        self.direction = 0
        self.outbound = False
        self.extreme = self.origin[1]

    def observe(self, c, i):
        pos = obj_pos(c, f"tin_{i}")
        if pos[2] <= .055 or abs(pos[0] - self.origin[0]) > .035:
            self._leave(c.stroke_spans[i])
            return
        c.shake_positions[i].append(pos)
        prev, self.previous = self.previous, pos
        if prev is None:
            return
        self._stroke(pos[1], c.stroke_spans[i])
        speed = np.linalg.norm(pos - prev) / c.dt
        loud = self._loudness(c, speed)
        c.envelopes[i].append(loud)
        c.guesses[i] = _classify(c.envelopes[i])
        self._sound(c, loud, speed)

    def _sound(self, c, loud, speed):
        if loud:
            c.custom_activity = loud
            c.custom_speed = speed


class Sorting(Tracker):
    def __init__(self, c):
        from .aud03_sorting import PICK_X, Y

        p = c.ep_spec.params
        starts = p.get("source_xy", [(PICK_X, y) for y in Y])
        contents = p.get("contents", [1, 2, 0])
        self.tins = [Tin(k, xy) for k, xy in zip(contents, starts)]
        c.envelopes = [[] for _ in Y]
        c.guesses = [None] * 3
        c.stroke_spans = [[] for _ in Y]
        c.shake_positions = [[] for _ in Y]

    def after(self, c):
        for i, tin in enumerate(self.tins):
            tin.observe(c, i)


def make_tracker(ctx):
    # Legacy and Sim26 pouring share a task ID but use different evidence.
    observer = vars(ctx.task).get("_audio_tracker")
    if observer is None:
        return Tracker()
    return _sim26_tracker(ctx, observer)


def _sim26_tracker(ctx, observer):
    # Scripted controllers own their stateful measurements.
    if ctx.scripted or not ctx.scene:
        return Tracker()
    tracker = observer(ctx)
    ctx.phase_start_s = {}
    callback = getattr(ctx, "on_post_physics", None)

    def record(c):
        c.phase_start_s.setdefault(c.phase, round(c.time_s, 4))
        if callable(callback):
            callback(c)

    ctx.on_post_physics = record
    return tracker
