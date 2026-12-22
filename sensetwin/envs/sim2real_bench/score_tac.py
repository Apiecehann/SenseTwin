"""Bind tactile observers to a single Bench episode."""

import math
import numpy as np

from .benchmark_scoring import Tracker
from .task_pose import obj_pos, obj_quat_xyzw, _task_positions


def make_tracker(ctx):
    from .score_bulb import Bulb
    from .score_wipe import Wipe
    from .score_zip import Zipper
    from .score_box import Box
    from .score_cap import Cap

    # Legacy tactile IDs reuse these numbers for different tasks.
    observers = {
        "tac_01_fragile_chip": Chip,
        "tac_02_automotive_connector": Connector,
        "tac_03_tilt_whiteboard_wipe": Wipe,
        "tac_04_lightbulb_screw": Bulb,
        "tac_05_card_swipe": Card,
        "tac_06_bimanual_zipper": Zipper,
        "tac_07_bimanual_damped_box": Box,
        "tac_08_bimanual_bottle_cap": Cap,
    }
    observer = observers.get(ctx.task.task_id)
    return observer(ctx) if observer else Tracker()


def tool(c, arm=None):
    servo = c.servo if arm is None else getattr(c.servo, arm)
    point = _task_positions(c, servo.tool_pos()[c.env_id])
    return point.detach().cpu().numpy().astype(float)


class Chip(Tracker):
    def __init__(self, c):
        from .tac_01_fragile_chip import _install_physics

        self.observe, self.contact = _install_physics(c, c.task.weld_bank)
        c.__dict__.setdefault("phase_start_s", {})
        c.__dict__.setdefault("control_mode", "policy")
        self.held = False
        self.support = 0.0

    def after(self, c):
        self.observe(c)
        f = c.pair_forces
        pinch = (f["pad_l_chip"], f["pad_r_chip"])
        if min(pinch) >= 0.34:
            self.held = True
        if self.held:
            self.transfer(c, max(pinch))

    def transfer(self, c, pinch):
        force = c.pair_forces["target_support"]
        if pinch >= 0.1:
            self.support = max(self.support, force)
            self.z = obj_pos(c, "chip_c")[2]
            c.release_drop_height_mm = None
            return
        self.held = False
        c.touchdown_force_n = self.support
        c.touchdown_detected = self.support >= 0.006
        height = self.z - c.ep_spec.params["chip_rest_z_m"]
        c.release_drop_height_mm = round(max(0.0, 1000 * height), 2)
        self.support = 0.0
        if c.touchdown_detected:
            c.emit(0.002, "chip_touchdown")


class Connector(Tracker):
    def __init__(self, c):
        c.butt_force = c.peak_mate = c.peak_pad = 0.0
        c.source_table_load = c.depth_before_release = 0.0
        c.butt_seen = c.drop_seen = False
        c.min_rim_gap = math.inf
        c.search_loads = []
        c.release_frames = 0
        self.contact_depth = math.inf
        self.picked = False

    def after(self, c):
        from .tac_02_automotive_connector import DECK, RIM

        depth = DECK + obj_pos(c, "deck")[2] - obj_pos(c, "plug")[2]
        jaw = c.pair_forces["plug_pad"]
        gap = tool(c)[2] - RIM
        self.observe(c, depth, jaw, gap)
        if jaw >= 0.1:
            self.picked = True
            c.depth_before_release = depth
        released = all((jaw < 0.1, gap > 0.052, depth >= 0.015))
        c.release_frames = c.release_frames + 1 if released else 0

    def observe(self, c, depth, jaw, gap):
        f = c.pair_forces
        if not self.picked:
            c.source_table_load = max(c.source_table_load, f["plug_table"])
        c.peak_pad = max(c.peak_pad, jaw)
        c.peak_mate = max(c.peak_mate, f["plug_receptacle"])
        if depth < 0.002:
            c.butt_force = max(c.butt_force, f["blade_deck"])
        self.mating(c, depth, gap, f)

    def mating(self, c, depth, gap, f):
        if f["plug_receptacle"] > 0:
            c.min_rim_gap = min(c.min_rim_gap, gap)
            self.search(c, depth, f["plug_receptacle"])

    def search(self, c, depth, load):
        from .tac_02_automotive_connector import STOP_DEPTH

        if all((not c.butt_seen, load > 3.5, depth < STOP_DEPTH - 0.005)):
            c.butt_seen = True
            self.contact_depth = depth
        c.drop_seen |= bool(depth > self.contact_depth + 0.002)
        if c.butt_seen and not c.drop_seen:
            c.search_loads.append(load)


class Card(Tracker):
    def __init__(self, c):
        from .task_kit import quat_rotate_vec

        q = obj_quat_xyzw(c, "reader")
        self.axes = np.array([quat_rotate_vec(q, v) for v in np.eye(3)])
        self.origin = obj_pos(c, "reader")
        c.entry_trace = []
        c.peak_housing = c.peak_reader = 0.0
        c.lifted = False
        c.pick_attempts = 1
        c.grip_history = {}
        self.previous = None
        self.start_swipe(c)

    @staticmethod
    def start_swipe(c):
        c.min_y, c.max_y = math.inf, -math.inf
        c.samples = c.loaded_samples = 0
        c.backward = 0.0
        c.exit_clear = False

    def after(self, c):
        from .task_kit import quat_rotate_vec

        q = obj_quat_xyzw(c, "card")
        low = obj_pos(c, "card") + quat_rotate_vec(q, (0, 0, -0.027))
        p = self.axes @ (low - self.origin)
        c.lifted |= bool(low[2] > 0.035)
        self.record(c, p, q)
        if not c.lifted:
            return
        along = self.axes @ quat_rotate_vec(q, (0, 1, 0))
        f = c.pair_forces
        c.peak_reader = max(c.peak_reader, f["card_reader"])
        c.peak_housing = max(c.peak_housing, f["housing_reader"])
        if self.inside(p, along):
            self.sample(c, p[1])
        else:
            self.leave(c, p[1])

    def leave(self, c, y):
        self.previous = None
        c.exit_clear |= bool(y > 0.118 and c.max_y >= 0.075)

    def record(self, c, p, q):
        from .task_kit import quat_up_z

        f = c.pair_forces
        if c.phase not in c.grip_history:
            c.grip_history[c.phase] = dict(
                card_xyz_m=obj_pos(c, "card").round(5).tolist(),
                tcp_xyz_m=tool(c).tolist(),
                left_n=f["left_card"],
                right_n=f["right_card"],
            )
        if c.lifted and c.step_idx % 30 == 0:
            c.entry_trace.append(
                [
                    c.step_idx,
                    *np.round(p * 1000, 2).tolist(),
                    quat_up_z(q),
                    f["card_reader"],
                    f["card_head"],
                    f["housing_reader"],
                ]
            )

    @staticmethod
    def inside(p, along):
        from .tac05_reader_geometry import SLOT_X, GAP, FLOOR

        points = p + np.linspace(-0.0395, 0.0395, 15)[:, None] * along
        inside = points[np.abs(points[:, 1]) <= 0.075]
        if not len(inside):
            return False
        return all(
            (
                np.abs(inside[:, 0] - SLOT_X).max() + 0.00038
                <= GAP / 2 + 0.0002,
                inside[:, 2].min() >= FLOOR - 0.001,
                inside[:, 2].max() <= 0.031,
            )
        )

    def sample(self, c, y):
        if self.previous is None:
            self.start_swipe(c)
        c.samples += 1
        c.loaded_samples += int(c.pair_forces["card_head"] > 0.015)
        c.min_y = min(c.min_y, y)
        c.max_y = max(c.max_y, y)
        if self.previous is not None:
            c.backward += max(0.0, self.previous - y)
        self.previous = y
