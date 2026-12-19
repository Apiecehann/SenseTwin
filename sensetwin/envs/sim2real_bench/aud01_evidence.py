"""Opt-in borrowed arrays, indexed by stable particle number."""

from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .aud01_boundary import COUNT, VOLUME
from .aud01_pbf import classify


@dataclass(frozen=True)
class Endpoint:
    x_cm: wp.array
    v_cm_s: wp.array
    region: wp.array
    kettle_cm: wp.transform


@dataclass(frozen=True)
class Interval:
    """Each correction times mass / dt is solver impulse in kg cm/s."""

    start_s: float
    dt_s: float
    before: Endpoint
    after: Endpoint
    kettle_cm_s: np.ndarray
    kettle_rad_s: np.ndarray
    fixed_cup_cm: wp.vec3
    candidates_cm: wp.array
    corrections_cm: wp.array
    mass_kg: float = VOLUME * 0.001


def rotation(pose):
    return Rotation.from_quat(np.array(pose.q))


class Recorder:
    def __init__(self, observer, water, iterations):
        self.observer = observer
        self.initial_v = wp.empty_like(water.v)
        self.initial_region = wp.empty_like(water.region)
        shape = (iterations + 1, COUNT)
        self.candidates = wp.empty(shape, dtype=wp.vec3)
        self.corrections = wp.empty(shape, dtype=wp.vec3)

    def begin(self, water):
        wp.copy(self.initial_v, water.v)
        wp.copy(self.initial_region, water.region)

    def finish(self, water, prev, pose, mug, t, dt):
        water.counts.zero_()
        wp.launch(
            classify,
            COUNT,
            inputs=[water.x, pose, mug, water.region, water.counts],
        )
        before = Endpoint(
            water.old, self.initial_v, self.initial_region, prev
        )
        after = Endpoint(water.x, water.v, water.region, pose)
        delta = rotation(pose) * rotation(prev).inv()
        v = (np.array(pose.p) - np.array(prev.p)) / dt
        self.observer(
            Interval(
                t,
                dt,
                before,
                after,
                v,
                delta.as_rotvec() / dt,
                mug,
                self.candidates,
                self.corrections,
            )
        )
