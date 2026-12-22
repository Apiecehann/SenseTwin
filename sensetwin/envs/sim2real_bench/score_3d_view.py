"""Select one world's solver contacts and adapt single-row task checks."""

from collections import Counter
from types import SimpleNamespace as Record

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
    values.update(evidence, env_id=0, scene=Scene(ctx))
    return Record(**values)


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
            buf = self.data.contact
            self.geom = wp.to_torch(buf.geom)
            self.dist = wp.to_torch(buf.dist)
            self.world = wp.to_torch(buf.worldid)

    def contact(self, ctx, time):
        n = int(self.data.nacon.numpy()[0])
        if n >= self.data.naconmax:
            raise RuntimeError("3D contact buffer exhausted")
        keep = self.world[:n] == ctx.env_id
        keep &= self.dist[:n] <= self.tolerance
        for i, j in self.geom[:n][keep].tolist():
            a, b = self.names[i], self.names[j]
            self.pairs.update(((a, b), (b, a)))

    def touch(self, first, second):
        return any(first in a and second in b for a, b in self.pairs)

    def pinch(self, target):
        return all(self.touch(pad, target) for pad in (
            "/left_pad/", "/right_pad/"
        ))

    def result(self, ctx):
        c = snapshot(ctx, observation=self, **vars(self))
        return ctx.task.check_success(c)
