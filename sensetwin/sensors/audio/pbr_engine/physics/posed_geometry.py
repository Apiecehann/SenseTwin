"""Posed component geometry with distinct emission and receive times."""
from __future__ import annotations

from functools import cached_property

import numpy as np

from .posed_track import pose_at


class _TrackGeometry:
    """Local G_i(emission, now) with world-frame source speed metadata."""

    def __init__(self, pose, times, world, sample_rate):
        self.pose = pose
        self.times = np.asarray(times, dtype=float)
        self.world = np.asarray(world, dtype=float)
        self.sample_rate = sample_rate

    @cached_property
    def motion_speeds(self):
        if len(self.pose) < 2:
            return 0.0, 0.0
        positions = self.pose[:, :3]
        steps = np.diff(positions, axis=0)
        holds = _step_holds(np.any(steps != 0.0, axis=1))
        translation = float(np.max(
            np.linalg.norm(steps, axis=1) * self.sample_rate / holds))
        quaternions = self.pose[:, 3:]
        same = (np.all(quaternions[:-1] == quaternions[1:], axis=1)
                | np.all(quaternions[:-1] == -quaternions[1:], axis=1))
        rotation_holds = _step_holds(~same)
        dots = np.abs(np.sum(quaternions[:-1] * quaternions[1:], axis=1))
        angles = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
        rotation = float(np.max(angles * self.sample_rate / rotation_holds))
        return translation, rotation

    @cached_property
    def bracket_bound(self):
        from .retarded_time import _bracket_bound

        return _bracket_bound(self.pose[:, :3], self.sample_rate)

    @cached_property
    def minimum_hold_steps(self):
        from .retarded_time import _minimum_hold_steps

        return _minimum_hold_steps(self.pose)

    def current(self, points, times):
        values = np.asarray(times, dtype=float)
        shape = values.shape
        position, quaternion = pose_at(
            self.pose, values.reshape(-1), self.sample_rate)
        world = position[:, None, :] + _rotate(
            points[None, :, :], quaternion[:, None, :])
        world = world.reshape(shape + (len(points), 3))
        return np.moveaxis(world, -2, 0)

    def local_receiver(self, receiver):
        position, quaternion = pose_at(
            self.pose, self.times, self.sample_rate)
        return _rotate(
            np.asarray(receiver) - position, quaternion, inverse=True)

    def distance(self, points, emission, receive):
        values = _emission_values(emission, receive, self.times)
        shape = values.shape
        flat = values.reshape(-1, len(self.times))
        position, quaternion = pose_at(
            self.pose, flat.reshape(-1), self.sample_rate)
        world = np.broadcast_to(self.world, (len(flat), len(self.times), 3))
        local = _rotate(
            world.reshape(-1, 1, 3) - position[:, None, :],
            quaternion[:, None, :], inverse=True)
        distance = np.linalg.norm(
            local.reshape(len(flat), len(self.times), 3)
            - points[:, None, :], axis=-1)
        return distance if values.ndim == 1 else distance.reshape(shape)

    def in_frame(self, rotation, translation):
        world = (self.world - translation) @ rotation
        return _TrackGeometry(
            self.pose, self.times, world, self.sample_rate)


def _step_holds(changed):
    holds = np.ones(len(changed), dtype=float)
    indices = np.flatnonzero(changed) + 1
    if not len(indices):
        return holds
    bounds = np.concatenate(([0], indices, [len(changed) + 1]))
    for index in range(len(indices)):
        left = bounds[index + 1] - bounds[index]
        right = bounds[index + 2] - bounds[index + 1]
        holds[bounds[index + 1] - 1] = min(left, right)
    return holds


def _emission_values(emission, receive, times):
    if not np.array_equal(receive, times):
        raise ValueError("posed receiver geometry must use current times")
    values = np.asarray(emission, dtype=float)
    if values.shape[-1] != len(times):
        raise ValueError("posed emission times must align with output times")
    return values


def _rotate(values, quaternions, inverse=False):
    vector = quaternions[..., :3]
    scalar = quaternions[..., 3:4]
    cross = np.cross(vector, values)
    sign = -1.0 if inverse else 1.0
    return values + 2.0 * sign * scalar * cross + 2.0 * np.cross(vector, cross)
