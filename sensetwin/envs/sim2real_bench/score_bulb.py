"""Index gate, grip damage and socket seating evidence."""

import math
import numpy as np
from .benchmark_scoring import Tracker
from .score_tac import tool
from .task_pose import obj_pos, obj_quat_xyzw
from .task_kit import quat_up_z, quat_yaw
from .tac_04_lightbulb_screw import PERCH, RIM, SEATED_Z_MAX, _SocketLoad


class Bulb(Tracker):
    def __init__(self, c):
        pair = c.pair_monitors["socket_load"]
        if not isinstance(pair, _SocketLoad):
            c.pair_monitors["socket_load"] = _SocketLoad(pair)
        c.bulb_damaged = c.thread_dropped = c.perched = c.seated = False
        c.peak_housing = c.peak_socket = c.peak_pinch = c.seat_load = 0.0
        c.clockwise = c.drop_depth = c.preload = 0.0
        c.entry_kind = "none"
        c.released_frames = 0
        c.transfer_rim_gap_m = c.min_held_pinch = math.inf
        c.damage_reason = ""
        c.damage_event = None
        self.entry = self.contact_z = self.previous = None
        self.peak_gate = 0.0
        self.held = self.unloaded = False
        self.source = obj_pos(c, "bulb")
        self.dst = obj_pos(c, "socket")

    def after(self, c):
        p = obj_pos(c, "bulb")
        q = obj_quat_xyzw(c, "bulb")
        f = c.pair_forces
        jaws = f["left_bulb"], f["right_bulb"]
        error = np.linalg.norm(p[:2] - self.dst[:2])
        if error > 0.004 and p[2] > RIM:
            up = float(np.clip(quat_up_z(q), -1.0, 1.0))
            gap = p[2] - 0.008 * math.sqrt(1 - up**2) - self.dst[2] - RIM
            c.transfer_rim_gap_m = min(c.transfer_rim_gap_m, gap)
        supported = error < 0.004 and p[2] <= PERCH + 0.0018
        self.grip(c, p, jaws, supported)
        self.rotation(c, quat_yaw(q), p[2], error)
        released = all(
            (
                max(jaws) < 0.1,
                f["stop_load"] > 0.08,
                np.linalg.norm(tool(c) - p) > 0.09,
            )
        )
        c.released_frames = c.released_frames + 1 if released else 0

    def grip(self, c, p, jaws, supported):
        f = c.pair_forces
        load = f["socket_load"]
        c.peak_pinch = max(c.peak_pinch, *jaws)
        c.peak_housing = max(c.peak_housing, f["housing_socket"])
        c.peak_socket = max(c.peak_socket, load)
        self.held |= min(jaws) >= 0.8
        airborne = np.linalg.norm(p - self.source) > 0.002
        if all((self.held, airborne, not supported, not c.seated)):
            c.min_held_pinch = min(c.min_held_pinch, *jaws)
        self.check_damage(c, jaws, load)

    def check_damage(self, c, jaws, load):
        if c.bulb_damaged:
            return
        reason = self.damage(c)
        if reason:
            c.bulb_damaged = True
            c.damage_reason = reason
            c.damage_event = dict(
                reason=reason,
                step=c.step_idx,
                phase=c.phase,
                left_n=jaws[0],
                right_n=jaws[1],
                socket_n=load,
            )

    @staticmethod
    def damage(c):
        if c.peak_pinch > 9.5:
            return "pinch overload"
        if c.peak_socket > 10:
            return "socket overload"
        return _grip_failure(c.min_held_pinch)

    def rotation(self, c, yaw, z, error):
        if error >= 0.004:
            self.previous = None
            return
        self.bearing(c, yaw, z)
        self.previous = yaw

    def bearing(self, c, yaw, z):
        if not c.thread_dropped:
            self.entry_step(c, z, c.pair_forces["gate_load"])
        if c.thread_dropped:
            self.tighten(c, z, yaw)

    def tighten(self, c, z, yaw):
        if self.previous is not None:
            c.clockwise -= math.remainder(yaw - self.previous, math.tau)
        stop = c.pair_forces["stop_load"]
        if all(
            (
                not c.seated,
                c.clockwise >= math.pi / 4,
                z <= SEATED_Z_MAX,
                stop >= 4.5,
            )
        ):
            c.seat_load = stop
            c.seated = True

    def entry_step(self, c, z, gate):
        if self.entry is None and abs(z - PERCH) < 0.0005:
            self.entry = z
        if all((not c.perched, gate > 0.8, abs(z - PERCH) < 0.002)):
            c.perched = True
            self.contact_z = z
        self.drop(c, z, gate)

    def drop(self, c, z, gate):
        if c.perched:
            self.index(c, z, gate)
            return
        self.direct(c, z)

    def direct(self, c, z):
        if self.entry is None:
            return
        if all((self.entry - z >= 0.005, c.pair_forces["ramp_load"] > 0.4)):
            c.thread_dropped = True
            c.entry_kind = "direct"
            c.drop_depth = self.entry - z

    def index(self, c, z, gate):
        self.peak_gate = max(self.peak_gate, gate)
        if gate:
            c.preload = 0.95 * (c.preload or gate) + 0.05 * gate
        depth = self.contact_z - z
        self.unloaded |= all((gate < 0.55 * self.peak_gate, depth > 0.001))
        if all((self.unloaded, depth >= 0.005)):
            c.thread_dropped = True
            c.entry_kind = "indexed"
            c.drop_depth = depth


def _grip_failure(load):
    return "lost opposed contact" if load < 0.8 else None
