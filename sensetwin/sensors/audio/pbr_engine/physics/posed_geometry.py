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
