"""One fixed-mass sample set and geometric volume observations."""

import math
from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from . import aud01_pbf as kernels
from .aud01_boundary import COUNT, SPACING, VOLUME
from .aud01_evidence import Recorder

ITERATIONS = 4


def bed(count, radius, floor):
    axis = np.arange(-radius, radius, SPACING)
    x, y = np.meshgrid(axis, axis)
    mask = x * x + y * y <= radius**2
    xy = np.column_stack([x[mask], y[mask]])
    xy = xy[np.argsort(np.linalg.norm(xy, axis=1))]
    z, i = np.divmod(np.arange(count), len(xy))
    return np.column_stack((xy[i], floor + (z + 0.5) * SPACING))


def seed(kettle, cup, prefill):
    n = round(prefill / VOLUME)
    water = bed(COUNT - n, 3.45, 0.4)
    rot = Rotation.from_quat(kettle[3:])
    return np.vstack(
        (rot.apply(water) + 100 * kettle[:3], bed(n, 2.85, 0.8) + cup * 100)
    ).astype(np.float32)


def transform(q):
    return wp.transform(
        wp.vec3(*(100 * q[:3])), wp.quat(*(q[3:] / np.linalg.norm(q[3:])))
    )


@dataclass(frozen=True)
class Volumes:
    time_s: float
    kettle_ml: float
    outside_ml: float
    cup_ml: float


class Liquid:
    def __init__(self, device, kettle, cup, prefill):
        self.device = wp.get_device(str(device))
        self.kettle = kettle.copy()
        self.cup = cup.copy()
        self.time = 0.0
        self.recorder = None
        self.outputs = [None, None]
        with wp.ScopedDevice(self.device):
            self.x = wp.array(seed(kettle, cup, prefill), dtype=wp.vec3)
            self.v = wp.zeros_like(self.x)
            self.old = wp.empty_like(self.x)
            self.dx = wp.empty_like(self.x)
            self.tmp = wp.empty_like(self.x)
            self.lam = wp.empty(COUNT, dtype=float)
            self.rho = wp.empty_like(self.lam)
            self.region = wp.empty(COUNT, dtype=int)
            self.counts = wp.zeros(3, dtype=int)
            self.grid = wp.HashGrid(128, 128, 128)
            self.grid.reserve(COUNT)
            self.observe()
        self.initial = self.latest
        self.history = [self.initial]

    def subscribe(self, observer):
        with wp.ScopedDevice(self.device):
            self.recorder = Recorder(observer, self, ITERATIONS)
            self.outputs = [
                self.recorder.candidates,
                self.recorder.corrections,
            ]

    def observe(self):
        self.counts.zero_()
        wp.launch(
            kernels.classify,
            COUNT,
            inputs=[
                self.x,
                transform(self.kettle),
                wp.vec3(*(100 * self.cup)),
                self.region,
                self.counts,
            ],
        )
        values = self.counts.numpy().astype(float) * VOLUME
        self.latest = Volumes(self.time, *values.tolist())

    def advance(self, kettle, cup, dt):
        n = max(1, math.ceil(dt * 720 - 1.0e-7))
        end = kettle.copy()
        if np.dot(self.kettle[3:], end[3:]) < 0:
            end[3:] *= -1
        prev = transform(self.kettle)
        with wp.ScopedDevice(self.device):
            for i in range(1, n + 1):
                q = self.kettle + (end - self.kettle) * (i / n)
                pose = transform(q)
                self.substep(prev, pose, wp.vec3(*(100 * cup)), dt / n)
                prev = pose

            self.kettle = end
            self.cup = cup.copy()
            self.observe()
            self.history.append(self.latest)

    def substep(self, prev, pose, mug, dt):
        if self.recorder:
            self.recorder.begin(self)
        self.step(prev, pose, mug, dt)
        if self.recorder:
            self.recorder.finish(self, prev, pose, mug, self.time, dt)
        self.time += dt

    def step(self, prev, pose, mug, dt):
        h = 2.65 * SPACING
        wp.launch(
            kernels.predict,
            COUNT,
            inputs=[self.x, self.v, self.old, prev, pose, mug, dt]
            + self.outputs,
        )
        self.grid.build(self.x, h)
        args = [self.grid.id, self.x]
        for index in range(1, ITERATIONS + 1):
            wp.launch(
                kernels.pbf_compute_lambda,
                COUNT,
                inputs=args + [self.lam, self.rho, h, VOLUME],
            )
            wp.launch(
                kernels.pbf_apply_delta,
                COUNT,
                inputs=args + [self.lam, self.dx, h, VOLUME],
            )
            wp.launch(
                kernels.constrain,
                COUNT,
                inputs=[self.x, self.dx, pose, mug, index] + self.outputs,
            )
        wp.launch(
            kernels.velocity, COUNT, inputs=[self.x, self.old, self.tmp, dt]
        )
        wp.launch(
            kernels.pbf_apply_xsph,
            COUNT,
            inputs=args + [self.tmp, self.rho, self.v, h, VOLUME],
        )
