"""One accepted control frame on the original physical clock."""

from dataclasses import dataclass, fields
from fractions import Fraction
from itertools import chain
from operator import index

import numpy as np

from sensetwin.sim.backends.newton_trial_motion import (
    Impulses, Interval, Motion,
)
from .audio_intervals import Candidate
from .audio_publication import require
from .physical_scene import finite, SCRAPE

HZ = 30


@dataclass(frozen=True, eq=False)
class Frame:
    index: int
    time_s: float
    state: np.ndarray
    action: np.ndarray
    candidates: tuple

    def samples(self, rate):
        """Half-open ownership on an episode-relative sample grid."""
        step = Fraction(index(rate), HZ)
        require(step > 0, "invalid sample rate")
        return slice(round(self.index * step), round((self.index + 1) * step))


def pack(env, ctx):
    rows = env.accepted_intervals
    require(len(rows), "missing accepted intervals")
    require(all(r.reaction is None for r in rows), "coupled drive")
    parts = list(chain.from_iterable(r.motion for r in rows))
    state, action = env.read_state_action()
    data = dict(
        state=state, action=action, time=ctx.time_s, index=ctx.step_idx,
        starts=[r.start for r in rows], attempts=[r.attempt for r in rows],
        lengths=[len(r.motion) for r in rows],
        offsets=[p.start for p in parts], duration=[p.dt for p in parts],
        contacts=[len(p.impulses.shape0) for p in parts],
        pose=[[p.before.pose, p.after.pose] for p in parts],
        twist=[[p.before.twist, p.after.twist] for p in parts],
    )
    for field in fields(Impulses):
        arrays = [getattr(p.impulses, field.name) for p in parts]
        data[field.name] = np.concatenate(arrays)
    return data


def unpack(scene, data, i):
    finite(data)
    require(data["index"] == i, "misordered control frame")
    time = data["time"].item()
    require(time == i / HZ, "incorrect action clock")
    state = data["state"]
    require(state.shape == scene["state"].shape, "incomplete state")
    width = 8 if scene["task"] == SCRAPE else 14
    require(data["action"].shape == (width,), "incomplete action")
    _validate(scene, data, time)
    parts = tuple(_parts(data))
    edges = np.cumsum(np.r_[0, data["lengths"]])
    rows = tuple(_rows(data, parts, edges))
    return Frame(i, time, state, data["action"], rows)


def _validate(scene, data, time):
    n = scene["steps"].item()
    for key in ("starts", "attempts", "lengths"):
        require(data[key].shape == (n,), f"incomplete {key}")
    starts = scene["origin"] + time + np.arange(n) / (HZ * n)
    _times(data["starts"], starts, "missing solver interval")
    require(np.all(data["lengths"] > 0), "empty partition")
    count = data["lengths"].sum()
    _durations(data, count, n)
    bodies = len(scene["body_label"])
    _size(data, "pose", (count, 2, bodies, 7))
    _size(data, "twist", (count, 2, bodies, 6))
    _contacts(data, count, len(scene["shape_label"]))


def _size(data, key, expected):
    require(data[key].shape == expected, f"incomplete {key}")


def _times(values, expected, message):
    require(np.allclose(values, expected, rtol=0, atol=1e-11), message)


def _durations(data, count, n):
    _size(data, "offsets", (count,))
    _size(data, "duration", (count,))
    dt = data["duration"]
    require(np.all(dt > 0), "invalid partition duration")
    first = np.cumsum(np.r_[0, data["lengths"][:-1]])
    span = np.add.reduceat(dt, first)
    _times(span, 1 / (n * HZ), "short solver partition")
    elapsed = np.cumsum(np.r_[0., dt[:-1]])
    base = np.repeat(elapsed[first], data["lengths"])
    _times(data["offsets"], elapsed - base, "partition gap")


def _contacts(data, count, shapes):
    _size(data, "contacts", (count,))
    require(np.all(data["contacts"] >= 0), "invalid contact count")
    total = data["contacts"].sum()
    for key in ("shape0", "shape1"):
        _size(data, key, (total,))
        ids = data[key]
        require(np.all((ids >= 0) & (ids < shapes)), "unknown collider")
    for key in ("position", "normal", "linear", "couple", "angular"):
        _size(data, key, (total, 3))


def _parts(data):
    start = 0
    for i, count in enumerate(data["contacts"]):
        end = start + count
        forces = Impulses(*(
            data[f.name][start:end] for f in fields(Impulses)
        ))
        pose, twist = data["pose"][i], data["twist"][i]
        yield Interval(
            float(data["offsets"][i]), float(data["duration"][i]),
            Motion(pose[0], twist[0]), Motion(pose[1], twist[1]), forces,
        )
        start = end


def _rows(data, parts, edges):
    for i, start in enumerate(data["starts"]):
        motion = parts[edges[i]:edges[i + 1]]
        yield Candidate(float(start), motion, int(data["attempts"][i]))
