"""Reaction loads for one excluded pair, at opening centres of mass."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, eq=False)
class Reaction:
    """Shape A receives [J, K_origin] per substep. B receives its negative."""

    pair: tuple[int, int]
    impulses: tuple

    def bind(self, manager, durations):
        pipeline = manager._collision_pipeline
        bodies = _bodies(pipeline.model, self.pair)
        _excluded(pipeline, self.pair)
        impulses = np.asarray(self.impulses, dtype=float)
        if impulses.shape != (len(durations), 6):
            raise ValueError("expected one spatial impulse per duration")
        return _Loads(bodies, pipeline.model.body_com.numpy(), impulses)


def _bodies(model, pair):
    a, b = pair
    if not 0 <= min(a, b) < max(a, b) < model.shape_count:
        raise ValueError("invalid reaction shapes")
    bodies = model.shape_body.numpy()[list(pair)]
    if bodies[0] == bodies[1]:
        raise ValueError("reaction requires distinct bodies")
    return bodies


def _excluded(pipeline, pair):
    if pipeline.broad_phase_mode != "explicit":
        raise ValueError("feedback requires explicit Newton pairs")
    pairs = pipeline.shape_pairs_filtered.numpy().reshape(-1, 2)
    if np.any(np.all(np.sort(pairs) == sorted(pair), axis=1)):
        raise ValueError("Newton already owns this contact")


def _at_mass_center(motion, com, body, impulse):
    pose = motion.pose[body]
    center = Rotation.from_quat(pose[3:]).apply(com[body]) + pose[:3]
    j, k = impulse[:3], impulse[3:]
    return np.r_[j, k - np.cross(center, j)]


class _Loads:
    def __init__(self, bodies, com, impulses):
        self.bodies = bodies
        self.com = com
        self.impulses = iter(impulses)
        self.applied = []

    def __call__(self, start, dt, motion):
        world = next(self.impulses)
        applied = np.zeros_like(motion.twist)
        for body, impulse in zip(self.bodies, (world, -world), strict=True):
            if body >= 0:
                applied[body] = _at_mass_center(
                    motion, self.com, body, impulse,
                )
        self.applied.append(applied)
        return applied / dt

    def work(self, motion):
        return sum(
            float(np.sum(j * step.after.twist))
            for j, step in zip(self.applied, motion, strict=True)
        )
