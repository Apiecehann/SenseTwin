"""Zipper breakaway, fold engagement, backing and dynamic tape poses."""

import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sensetwin.sim.backends.newton_welds import relative_pose
from .benchmark_scoring import Tracker
from .tac06_contacts import normals, pad_resultant, pad_monitors, tool
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec, quat_yaw
from .tac_06_bimanual_zipper import (
    _local,
    STROKE,
    OPEN_Y,
    FOOT_Z,
    LEAVES,
    N_ZIP_STATIONS,
    TAPE_ANGLE,
)


class Zipper(Tracker):
    def __init__(self, c):
        pad_monitors(
            c,
            ("/CanvasPouch/Collision/Tail", "/ZipperSlider/Collision/Ring"),
        )
        self.bank = c.task.weld_bank
        self.ids = [c.env_id]
        self.index = torch.tensor(self.ids, device=c.device)
        self.src = obj_pos(c, "pouch")
        c.snag_fraction = float(c.ep_spec.params.get("snag_y_frac", 0.5))
        c.open_local = _local(c, obj_pos(c, "slider"))
        c.stage = "breakaway"
        c.snagged = c.cleared = c.slipped = False
        c.snag_at = c.clear_back = c.clear_lift = None
        c.max_disp = c.max_yaw = c.shear = c.peak_shear = c.anchor = (
            c.holdback
        ) = 0.0
        self.angle = None
        self.tapes(c, 0.0)
        self.stations(c, c.open_local[1])

    def latch(self, c, enabled):
        pose = None
        if enabled:
            a, b = (
                c.scene[k].data.root_link_pose_w.torch[self.ids]
                for k in ("pouch", "slider")
            )
            pose = relative_pose(a, b)
        self.bank.set_enabled(
            "fold", enabled, env_ids=self.ids, relative_poses=pose
        )

    def tapes(self, c, fraction):
        angle = TAPE_ANGLE * (1 - float(np.clip(fraction, 0, 1)))
        if self.angle is not None and abs(angle - self.angle) < 0.00016:
            return
        self.angle = angle
        pose = torch.tensor(
            [[0.0, OPEN_Y, FOOT_Z, 0.0, 0.0, 0.0, 1.0]], device=c.device
        )
        for sign, key, _ in LEAVES:
            pose[0, 5], pose[0, 6] = (
                math.sin(-sign * angle / 2),
                math.cos(angle / 2),
            )
            self.bank.set_enabled(
                key, True, env_ids=self.ids, relative_poses=pose
            )

    def stations(self, c, y):
        root = c.scene["pouch"].data.root_link_pose_w.torch[c.env_id]
        origin = root[:3].detach().cpu().numpy()
        rotation = Rotation.from_quat(obj_quat_xyzw(c, "pouch"))
        length = (STROKE + 0.014) / N_ZIP_STATIONS
        for i in range(N_ZIP_STATIONS):
            row = OPEN_Y - 0.005 + (i + 0.5) * length
            opening = 1.0 / (
                1.0 + math.exp(np.clip((y - row) / 0.0042, -700, 700))
            )
            slope = math.atan(0.0038 * opening * (1 - opening) / 0.0042)
            for side, letter in ((-1, "l"), (1, "r")):
                name = f"zip_{letter}_{i}"
                p = origin + rotation.apply(
                    [side * 0.0038 * opening, row, FOOT_Z]
                )
                q = (
                    rotation * Rotation.from_euler("z", side * slope)
                ).as_quat()
                pose = root.new_tensor([[*p, *q]])
                c.scene[name].write_root_pose_to_sim_index(
                    root_pose=pose, env_ids=self.index
                )

    def after(self, c):
        pos = _local(c, obj_pos(c, "slider"))
        tcp = _local(c, tool(c, "right"))
        q = obj_quat_xyzw(c, "pouch")
        axis = quat_rotate_vec(q, (0, 1, 0))
        c.holdback = -float(pad_resultant(c, "left") @ axis)
        c.shear = float(pad_resultant(c, "right") @ axis)
        c.anchor = min(normals(c, "left"))
        progress = pos[1] - c.open_local[1]
        self.tapes(c, progress / STROKE)
        self.stations(c, pos[1])
        self.advance(c, pos, tcp, progress)
        if c.snagged and not c.cleared:
            self.slip(c, tcp)
        c.max_disp = max(
            c.max_disp,
            float(np.linalg.norm(obj_pos(c, "pouch") - self.src)),
        )
        yaw = math.remainder(quat_yaw(q) - math.pi, math.tau)
        c.max_yaw = max(c.max_yaw, abs(math.degrees(yaw)))

    def slip(self, c, tcp):
        c.peak_shear = max(c.peak_shear, c.shear)
        if min(normals(c, "right")) < 0.15 and tcp[1] - self.tcp[1] > 0.017:
            c.slipped = True

    def advance(self, c, pos, tcp, progress):
        if c.stage == "breakaway":
            self.start(c)
        elif c.stage == "glide":
            self.fold(c, pos, tcp, progress)
        else:
            self.reverse(c, pos)

    def start(self, c):
        if c.anchor >= 1.5 and c.shear > 0.65:
            self.bank.set_enabled(
                "initial_stiction", False, env_ids=self.ids
            )
            c.stage = "glide"

    def fold(self, c, pos, tcp, progress):
        if progress >= STROKE * c.snag_fraction:
            self.latch(c, True)
            c.snagged, c.snag_at = True, progress
            self.pos, self.tcp = pos.copy(), tcp.copy()
            c.stage = "snag"

    def reverse(self, c, pos):
        if all((c.stage == "snag", c.shear < -0.18, c.anchor >= 1.5)):
            self.latch(c, False)
            c.stage = "backing"
        elif c.stage == "backing":
            self.back(c, pos)

    def back(self, c, pos):
        back, lift = self.pos[1] - pos[1], pos[2] - self.pos[2]
        if all((back >= 0.0078, lift >= 0.0016, c.anchor >= 1.5)):
            c.clear_back, c.clear_lift = back, lift
            c.stage, c.cleared = "clear", True
        elif pos[1] >= self.pos[1] + 0.0003:
            self.latch(c, True)
            c.stage = "snag"
