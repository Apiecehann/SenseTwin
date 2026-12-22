"""Select one world's solver contacts and adapt single-row task checks."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace as Record

import numpy as np
import torch
import warp as wp

from .benchmark_scoring import Tracker


def row(ctx, tensor):
    i = ctx.env_id
    return tensor[i:i + 1]


def local(ctx, poses):
    selected = row(ctx, poses).clone()
    origins = getattr(ctx.scene, "env_origins", None)
    if origins is not None:
        selected[..., :3] -= origins[ctx.env_id]
    return selected


class Scene:
    """Read-only inputs for legacy predicates indexing row zero."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __getitem__(self, name):
        return Record(data=Data(self.ctx, self.ctx.scene[name].data))


class Data:
    def __init__(self, ctx, data):
        self.ctx = ctx
        self.data = data

    def __getattr__(self, key):
        select = local if key.endswith("_pose_w") else row
        return Record(torch=select(self.ctx, getattr(self.data, key).torch))


def snapshot(ctx, **evidence):
    values = vars(ctx).copy()
    values.update(evidence, env_id=0, scene=Scene(ctx), _pose_source=ctx)
    return Record(**values)


_frame = ContextVar("bench_contact_frame", default=None)


@contextmanager
def contact_frame():
    """Share solver data only during one substep's callbacks."""
    token = _frame.set({})
    try:
        yield
    finally:
        _frame.reset(token)


def _contacts(tracker):
    cache = _frame.get()
    key = id(tracker.data), tracker.tolerance
    if cache is None:
        return _read_contacts(tracker)
    if key not in cache:
        cache[key] = _read_contacts(tracker)
    return _resolve(cache, key, tracker)


def _resolve(cache, key, tracker):
    if isinstance(cache[key], np.ndarray):
        cache[key] = _decode(tracker, cache[key])
    return cache[key]


def _fields(tracker):
    # Pack native int32 indices and float32 distance bits without rounding.
    count = tracker.count.reshape(1)
    return (
        count, tracker.world, tracker.geom.flatten(),
        tracker.dist.view(torch.int32),
    )


def peak_rows(contact, peaks, flag):
    """Share the first force read with an ordinary solver observer."""
    solver = getattr(contact, "__func__", None) is Contacts.contact
    if not solver or peaks.dtype != torch.float32:
        status = flag.expand(len(peaks), 1)
        rows = torch.cat((peaks, status), dim=1).tolist()
        return rows, rows[0][-1]
    tracker = contact.__self__
    fields = _fields(tracker)
    data = (flag.view(torch.int32), peaks.flatten().view(torch.int32))
    host = torch.cat((*data, *fields)).cpu().numpy()
    end = 1 + peaks.numel()
    key = id(tracker.data), tracker.tolerance
    # Decode on callback so invalid force indices still fail first.
    _frame.get()[key] = host[end:]
    rows = host[1:end].view(np.float32).reshape(peaks.shape).tolist()
    return rows, host[:1].view(np.float32)[0]


def _read_contacts(tracker):
    return _decode(tracker, torch.cat(_fields(tracker)).cpu().numpy())


def _decode(tracker, raw):
    n = int(raw[0])
    if n >= tracker.data.naconmax:
        raise RuntimeError("3D contact buffer exhausted")
    size = tracker.world.numel()
    world = raw[1:1 + n]
    start = 1 + size
    pairs = raw[start:start + 2 * n].reshape(n, 2)
    dist = raw[1 + 3 * size:][:n].view(np.float32)
    keep = dist <= np.float32(tracker.tolerance)
    result = {}
    for w, (i, j) in zip(world[keep].tolist(), pairs[keep].tolist()):
        a, b = tracker.names[i], tracker.names[j]
        result.setdefault(w, set()).update(((a, b), (b, a)))
    return result


class Contacts(Tracker):
    tolerance = 0.0002

    def __init__(self):
        self.frames = {}
        self.hits = Counter()
        self.pairs = set()
        self.names = None

    def before(self, ctx):
        self.pairs.clear()
        if self.names is None:
            solver = ctx.sim.physics_manager._solver
            model = solver.mj_model
            self.names = [
                model.geom(i).name or "" for i in range(model.ngeom)
            ]
            self.data = solver.mjw_data
            self.count = wp.to_torch(self.data.nacon)
            buf = self.data.contact
            self.geom = wp.to_torch(buf.geom)
            self.dist = wp.to_torch(buf.dist)
            self.world = wp.to_torch(buf.worldid)

    def contact(self, ctx, time):
        self.pairs.update(_contacts(self).get(ctx.env_id, ()))

    def touch(self, first, second):
        return any(first in a and second in b for a, b in self.pairs)

    def pinch(self, target):
        return all(self.touch(pad, target) for pad in (
            "/left_pad/", "/right_pad/"
        ))

    def result(self, ctx):
        c = snapshot(ctx, observation=self, **vars(self))
        return ctx.task.check_success(c)
