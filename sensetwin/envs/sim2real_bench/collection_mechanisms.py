"""Reduced mechanism rules for v2 collection. SI units, no phase or audio inputs.

Original (single-arm) Omni fixtures only. The new dual-arm HPL814 model has its
own four-hook contact solver and must never share its episode ID with this one.
"""
from __future__ import annotations

import math
import numpy as np


def drive_engaged(delta, bit_axis, screw_axis, force):
    """Require contact at the tip, axial alignment and proximity at the same tick."""
    normal = float(np.dot(delta, screw_axis))
    radial = np.linalg.norm(delta - normal * np.asarray(screw_axis))
    return bool(force > .001 and -.004 <= normal <= .006 and radial <= .004
                and np.dot(bit_axis, screw_axis) >= math.cos(math.radians(10)))


def rail_ends(offset, rotation, frame):
    """Local XYZ of both bottom blade ends in the sloping socket frame."""
    ends = np.array([[0., .061, -.025], [0., -.061, -.025]])
    pts = (ends @ rotation.T + offset) @ frame
    # 12.96 mm between wall centres, 2.6 mm walls, 2.6 mm blade.
    return tuple(bool(abs(x) <= .00388 and abs(y - nominal) <= .0055
                      and .004 <= z <= .010) for (x,y,z), nominal in zip(pts, ends[:,1]))


def observe_socket(c, offset, rotation, frame, force, opening, tcp_height):
    ends = rail_ends(offset, rotation, frame)
    c.slot_ends = ends
    if all(ends) and force > .001:
        c.slot_contact_ticks += 1
    else:
        c.slot_contact_ticks = 0
    if not all(ends) and c.latch_clicked:
        c.slot_rebounded = True
    if c.slot_contact_ticks >= 2 and not c.latch_clicked:
        c.latch_clicked = True
        c.click_time_s = c.time_s
        c.emit(.038, "ddr4_dual_wing_latch_click")
    # Full gap, not half the Robotiq aperture. Do not teleport RAM into place.
    if (c.latch_clicked and c.release_time_s is None and c.time_s > c.click_time_s
            and opening >= .022 and tcp_height >= .062):
        c.release_time_s = c.time_s
    return ends


def advance_lid(c, x, y, z, seal_height):
    """Single-arm proxy: lid follows the tab only while loaded. Each hinge has
    its own measured contact. Absolute target progress cannot create a snap.
    """
    f = float(c.pair_forces["finger_lid"])
    prev = (c.lid_dx, c.lid_dy, c.lid_dh, c.ang_front, c.ang_right)
    if f > .001 and not c.seal_compressed and math.hypot(x-c.lid_dx, y-c.lid_dy) < .018:
        c.peak_seal_force_n = max(c.peak_seal_force_n, f)
        if c.tab_xy is not None:
            c.lid_dx += x - c.tab_xy[0]
            c.lid_dy += y - c.tab_xy[1]
        c.tab_xy = (x, y)
        if math.hypot(c.lid_dx, c.lid_dy) < .002:
            c.lid_dh = min(c.lid_dh, max(0., z - seal_height - .0255))
            if c.lid_dh <= .0008:
                c.seal_compressed = True
                c.emit(.010, "silicone_gasket_seated")
    else:
        c.tab_xy = None
    if c.seal_compressed:
        for side, px, py, energy in (("front", -.080, 0., .036), ("right", 0., -.070, .038)):
            if (not getattr(c, side+"_snapped") and c.pair_forces["finger_"+side] > .001
                    and math.hypot(x-px, y-py) <= .020 and z <= seal_height + .025):
                setattr(c, "ang_"+side, 0.)
                setattr(c, side+"_snapped", True)
                c.emit(energy, "locknlock_"+side+"_wing_snap")
    return prev != (c.lid_dx, c.lid_dy, c.lid_dh, c.ang_front, c.ang_right)


class Cycle:
    """Order witnesses for props driven by kinematic geometry, not contact forces
    between two kinematic bodies. Events must happen on separate samples."""
    def __init__(self):
        self.stage = 0
        self.steps = []
        self.tick = 0

    def update(self, *conditions):
        self.tick += 1
        if self.stage < len(conditions) and conditions[self.stage]:
            self.stage += 1
            self.steps.append(self.tick)

    def staple(self, xyz, head_rad, carried, in_tray):
        x,y,z = xyz
        inside = carried and abs(x) <= .016 and .070 <= y <= .095 and .018 <= z <= .028
        if self.stage == 1 and not inside:
            self.stage = 0
            self.steps.clear()
        self.update(inside and head_rad > math.radians(10),
                    inside and head_rad <= math.radians(3.3),
                    head_rad >= math.radians(12.75), in_tray and not carried)

    def battery(self, xyz, spring, button, braced):
        x,y,z = xyz
        in_bay = abs(x) <= .006 and -.034 <= y <= -.010 and .020 <= z <= .036
        if self.stage == 1 and (not braced or spring <= 0):
            self.stage = 0
            self.steps.clear()
        if self.stage >= 2 and not in_bay:
            self.stage = 0
            self.steps.clear()
        self.update(braced and spring >= .0025,
                    braced and in_bay and .001 <= spring < .0025 and button < .0001,
                    braced and in_bay and button >= .0012,
                    in_bay and button < .0001)
