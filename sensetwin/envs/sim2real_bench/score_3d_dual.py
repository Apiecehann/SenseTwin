"""World-local evidence for bimanual placement tasks D06 through D08."""

import math
from collections import Counter
from types import SimpleNamespace as Record

from scipy.spatial.transform import Rotation

from sensetwin.sim.backends.newton_welds import relative_pose

from .d06_control import array, pose
from .d06_pen_capping import COLORS, registration
from .score_3d_view import Contacts, local, snapshot


def latch(ctx, c, tag):
    bank = ctx.task.weld_bank
    body = c.scene["body_" + tag].data.root_link_pose_w.torch
    cap = c.scene["cap_" + tag].data.root_link_pose_w.torch
    bank.set_enabled(
        "seat_" + tag, True, env_ids=[ctx.env_id],
        relative_poses=relative_pose(body, cap),
    )


class Markers(Contacts):
    def __init__(self):
        super().__init__()
        self.seats = {}
        self.history = []
        self.impact = Counter()
        self.dwell = Counter()

    def after(self, ctx):
        c = snapshot(ctx)
        for tag in COLORS:
            if tag not in self.seats:
                self.measure(ctx, c, tag)

    def measure(self, ctx, c, tag):
        body = pose(c, "body_" + tag)
        depth, offset, tilt, height = registration(body, pose(c, "cap_" + tag))
        if depth < .004:
            force = ctx.pair_forces["mate_" + tag]
            self.impact[tag] = max(self.impact[tag], force)
        aligned = offset + .021 * math.sin(tilt) < .0008
        seated = all((.0301 <= depth <= .032, aligned, height >= .065))
        self.dwell[tag] = (self.dwell[tag] + 1) * int(seated)
        if self.dwell[tag] == 4:
            latch(ctx, c, tag)
            self.seats[tag] = dict(
                frame=ctx.step_idx, depth_mm=depth * 1000,
                lateral_mm=offset * 1000, height_mm=height * 1000,
                axis_error_deg=math.degrees(tilt),
            )
            self.history.append(("seat_" + tag, ctx.step_idx))

    def result(self, ctx):
        seated = len(self.seats) == len(COLORS)
        clear = not self.touch("/Pen", "/Robot")
        self.phase = "done" if seated and clear else "seating"
        return ctx.task.check_success(snapshot(ctx, capping=self))


class Glasses(Contacts):
    def __init__(self):
        super().__init__()
        self.history = []
        self.folded = {}
        self.start = {}
        self.max_height = 0.
        self.release_frame = None

    def link(self, name):
        data = self.art.data.body_link_pose_w.torch
        point = array(data[0, self.links.index(name)])
        return point[:3], Rotation.from_quat(point[3:])

    def angle(self, side):
        sign = 1 if side == "Left" else -1
        i = self.joints.index("Hinge" + side)
        return sign * math.degrees(self.art.data.joint_pos.torch[0, i].item())

    def observe_angles(self, ctx):
        for side in ("Left", "Right"):
            angle = self.angle(side)
            start = self.start.setdefault(side, angle)
            if angle >= 85 and start < 85:
                self.folded.setdefault(side, dict(
                    start_deg=start, degrees=angle, frame=ctx.step_idx
                ))

    def after(self, ctx):
        self.art = snapshot(ctx).scene["glasses"]
        art = ctx.scene["glasses"]
        self.links = list(art.body_names)
        self.joints = list(art.joint_names)
        self.observe_angles(ctx)
        height = self.link("Frame")[0][2]
        self.max_height = max(self.max_height, float(height))
        self.lifted = self.max_height > .136
        self.release(ctx)

    def release(self, ctx):
        supported = ctx.pair_forces["velvet_contact"] > 0
        clear = not self.touch("/Glasses/", "/Robot")
        if not all((clear, supported, self.lifted)):
            self.release_frame = None
        elif self.release_frame is None:
            self.release_frame = ctx.step_idx

    def result(self, ctx):
        self.phase = "done" if self.release_frame is not None else "handling"
        return ctx.task.check_success(snapshot(ctx, folding=self))


def tool(ctx, arm):
    return Record(tool_pos=lambda: local(ctx, arm.tool_pos()))


class Frame(Contacts):
    def __init__(self):
        super().__init__()
        self.steps = 0

    def after(self, ctx):
        c = snapshot(ctx)
        frame = pose(c, "frame")[0]
        board = pose(c, "pegboard")[0]
        clear = not self.touch("/GlasslessWoodFrame/", "/Robot")
        high = frame[2] > board[2] + .060
        supported = ctx.pair_forces["frame_pegs"] > 0.
        self.steps = self.steps + 1 if all((clear, high, supported)) else 0

    def result(self, ctx):
        servo = Record(
            left=tool(ctx, ctx.servo.left), right=tool(ctx, ctx.servo.right)
        )
        c = snapshot(ctx, servo=servo, hang_settled_steps=self.steps)
        return ctx.task.check_success(c)
