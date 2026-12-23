"""A05 shaft and tip kinematics on accepted Newton partitions."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Drive,
)

from .aud05_law import AXIAL, SCALE, TENSION_PER_RAD
from .aud05_sensing import BLADE


def _index(scene, suffix):
    matches = np.char.endswith(scene["body_label"], suffix)
    i, = np.flatnonzero(matches)
    return i


@dataclass(frozen=True)
class Track:
    spline: CubicHermiteSpline

    def __call__(self, times):
        position = self.spline(times)
        speed = self.spline(times, 1)
        return Drive(position[:, :3], speed[:, :3], position[:, 3],
                     speed[:, 3], self.spline(times, 2)[:, 3])


class Trajectory:
    def __init__(self, scene):
        self.pick = _index(scene, "/SoftGripPick")
        self.peg = _index(scene, "/SingleStringUkulele/Button")
        self.offset = np.asarray(BLADE)-scene["body_com"][self.pick]
        self.origin = float(scene["origin"])
        self.opening = scene["tuning"][3]

    def endpoint(self, motion):
        pose = motion.pose[self.pick]
        twist = motion.twist[self.pick]
        rotation = Rotation.from_quat(pose[3:])
        position = pose[:3]+rotation.apply(BLADE)
        velocity = twist[:3]+np.cross(twist[3:], rotation.apply(self.offset))
        button = Rotation.from_quat(motion.pose[self.peg, 3:])
        takeup = SCALE*TENSION_PER_RAD/AXIAL
        angle = button.as_rotvec()[0]-self.opening
        rate = motion.twist[self.peg, 3]
        return np.r_[position, takeup*angle], np.r_[velocity, takeup*rate]

    def partitions(self, candidate):
        for part in candidate.motion:
            start = candidate.start-self.origin+part.start
            end = start+part.dt
            a, va = self.endpoint(part.before)
            b, vb = self.endpoint(part.after)
            spline = CubicHermiteSpline([start, end], [a, b], [va, vb])
            yield start, end, Track(spline)
