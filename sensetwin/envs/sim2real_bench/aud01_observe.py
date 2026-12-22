"""Measure the A01 spout and retained-volume cutoff."""

import numpy as np

from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec

TARGET = 21.60


def outlet(c):
    q = obj_quat_xyzw(c, "kettle")
    return obj_pos(c, "kettle") + quat_rotate_vec(q, (0, 0.048, 0.095))


def observe(c):
    c.phase_frames.setdefault(c.phase, c.step_idx)
    lip_delta = outlet(c) - obj_pos(c, "mug")
    if np.linalg.norm(lip_delta[:2]) <= 0.036:
        c.rim_clearance = min(c.rim_clearance, lip_delta[2] - 0.118)


def sample_turn(c):
    water = c.continuum_water.latest
    if c.turn is None and water.cup_ml >= TARGET - 2.5:
        c.turn = water
