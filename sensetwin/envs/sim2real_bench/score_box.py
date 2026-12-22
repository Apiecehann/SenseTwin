"""Pressure seal and damping of the tray and lid."""

import math
import numpy as np
import torch
from .benchmark_scoring import Tracker
from .tac06_contacts import normals, pad_resultant, pad_monitors, tool
from .task_kit import obj_pos, obj_quat_xyzw, quat_up_z
from .tac_07_bimanual_damped_box import BASE_MASS, LID_MASS, REVEAL


class Box(Tracker):
    def __init__(self, c):
        pad_monitors(c, ("GiftBoxTray", "GiftBoxLid"))
        c.seal_open = c.drop_seen = False
        c.balanced = c.max_balanced = c.rest_frames = 0
        c.break_load = c.drop_load = None
        c.max_lift = c.max_gap = c.peak_drag = 0.0
        c.load = c.left_load = c.seal_load_time = 0.0
        self.source = obj_pos(c, "base")
        self.reference = 0.0
        self.prev = None
        self.gap = REVEAL
        self.force = torch.zeros((1, 1, 3), device=c.device)
        self.ids = torch.tensor([c.env_id], device=c.device)
        self.apply(c, 0.0)

    def after(self, c):
        base, lid = (obj_pos(c, k) for k in ("base", "lid"))
        c.left_load = float(pad_resultant(c, "left")[2])
        c.load = float(pad_resultant(c, "right")[2])
        jaws = (*normals(c, "left"), *normals(c, "right"))
        if not c.seal_open:
            self.seal(c, self.balanced(c, base, lid, jaws))
        gap = lid[2] - base[2]
        self.damp(c, gap)
        self.unload(c)
        c.max_lift = max(c.max_lift, base[2] - self.source[2])
        c.max_gap = max(c.max_gap, gap)
        f = c.pair_forces
        rest = all(
            (
                f["lid_support"] > 0.55 * LID_MASS * 9.81,
                f["base_support"] > 0.55 * BASE_MASS * 9.81,
                max(jaws) < 0.1,
            )
        )
        c.rest_frames = c.rest_frames + 1 if rest else 0

    def balanced(self, c, base, lid, jaws):
        offsets = np.stack((tool(c, "left") - base, tool(c, "right") - lid))
        slip = np.inf
        if self.prev is not None:
            slip = np.linalg.norm(offsets - self.prev, axis=1).max()
        self.prev = offsets
        up = min(quat_up_z(obj_quat_xyzw(c, k)) for k in ("base", "lid"))
        return all(
            (
                min(jaws) >= 1.8,
                max(jaws) <= 7.5,
                up > math.cos(math.radians(3.5)),
                slip < 0.00065,
            )
        )

    def seal(self, c, valid):
        c.balanced = c.balanced + 1 if valid else 0
        c.max_balanced = max(c.max_balanced, c.balanced)
        self.tension(c)

    def tension(self, c):
        separating = min(
            c.load - LID_MASS * 9.81, -c.left_load + BASE_MASS * 9.81
        )
        c.seal_load_time = (
            c.seal_load_time + c.dt if separating >= 1.4 else 0.0
        )
        if c.seal_load_time >= 0.18:
            c.task.weld_bank.set_enabled(
                "vacuum_seal", False, env_ids=[c.env_id]
            )
            c.seal_open, c.break_load = True, c.load

    def unload(self, c):
        self.reference = max(self.reference, c.break_load or 0.0)
        if c.left_load < -0.25:
            self.reference = max(self.reference, c.load)
        if all(
            (
                not c.drop_seen,
                c.seal_open,
                self.reference > 1.4,
                c.load < 0.55 * self.reference,
                min(normals(c, "right")) >= 1.8,
            )
        ):
            c.drop_seen, c.drop_load = True, c.load

    def damp(self, c, gap):
        velocity = (gap - self.gap) / c.dt
        self.gap = gap
        if c.seal_open:
            overlap = np.clip((0.0304 - gap) / (0.0304 - REVEAL), 0.0, 1.0)
            drag = float(np.clip(14.0 * overlap * velocity, -0.65, 0.65))
            c.peak_drag = max(c.peak_drag, abs(drag))
            self.apply(c, drag)

    def apply(self, c, drag):
        self.force[0, 0, 2] = drag
        for key, force in (("base", self.force), ("lid", -self.force)):
            composer = c.scene[key].permanent_wrench_composer
            composer.set_forces_and_torques_index(
                forces=force, env_ids=self.ids, is_global=True
            )
