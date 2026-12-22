"""Physical pickup, placement and support evidence for D01 through D04."""

import numpy as np

from .d01_motion import pose
from .d02_hang import thread_depth
from .d03_assets import VARIANTS
from .score_3d_view import Contacts, snapshot
from .task_pose import obj_pos


class Stack(Contacts):
    def __init__(self):
        super().__init__()
        self.held = {}
        self.releases = {}

    def after(self, ctx):
        c = snapshot(ctx)
        self.layer(c, "mid", "base")
        self.layer(c, "top", "mid")
        self.release_gaps = list(self.releases.values())

    def layer(self, c, layer, support):
        label = "/Block" + layer.title() + "/"
        if self.pinch(label):
            moved = obj_pos(c, "block_" + layer)
            below = obj_pos(c, "block_" + support)
            self.held[layer] = max(0., moved[2] - below[2] - .040)
            self.releases.pop(layer, None)
        elif layer in self.held and not self.touch(label, "/Robot/"):
            self.releases[layer] = self.held.pop(layer)


MUG = "/CeramicMug/Collision/"
RACK = "/MugRack/Collision/"
PEG = RACK + "target"
WALL = MUG + "wall_w"


def tilt(c, name):
    up = pose(c, name)[1].as_matrix()[2, 2]
    return np.degrees(np.arccos(np.clip(up, -1., 1.)))


class Mug(Contacts):
    def __init__(self):
        super().__init__()
        self.peak_flip = self.max_rack_tilt = self.pre_release_depth = 0.
        self.hanging_frames = 0

    def after(self, ctx):
        c = snapshot(ctx)
        depth = thread_depth(c)
        if self.pinch(WALL):
            self.hits["bilateral_rim"] += 1
            self.pre_release_depth = depth
        if obj_pos(c, "mug")[2] > .06:
            self.peak_flip = max(self.peak_flip, tilt(c, "mug"))
        self.max_rack_tilt = max(self.max_rack_tilt, tilt(c, "rack"))
        self.rack_contacts(depth)
        self.suspension()

    def rack_contacts(self, depth):
        for name in ("target", "post", "base", "neighbor_"):
            self.hits["robot_peg"] += int(self.touch("/Robot/", RACK + name))
        premature = self.touch(MUG, PEG) and depth <= 0.
        self.hits["turn_peg_contacts"] += int(
            premature or self.touch(MUG, RACK + "neighbor_")
        )

    def suspension(self):
        contacts = dict(
            robot=self.touch(MUG, "/Robot/"),
            table=self.touch(MUG, "/Table"),
            post=self.touch(MUG, RACK + "post"),
            foot=self.touch(MUG, RACK + "base"),
            neighbors=self.touch(MUG, RACK + "neighbor_"),
            wall_peg=self.touch(WALL, PEG),
        )
        free = not any(contacts.values())
        contacts["ear_peg"] = self.touch(MUG + "ear_", PEG)
        self.final_contacts = contacts
        stable = free and contacts["ear_peg"]
        self.hanging_frames = self.hanging_frames + 1 if stable else 0


SHELF = "/RoofedBookshelf/Collision/"
BOOK = "/TargetBook/Collision/"
CAM = "/WristD405Rig/"
ARM = "/Robot/"


class Book(Contacts):
    def __init__(self):
        super().__init__()
        self.stable = 0

    def after(self, ctx):
        tier, _ = VARIANTS[ctx.ep_spec.variant_id % len(VARIANTS)]
        floor = SHELF + ("bottom_col", "middle_col")[tier]
        roof = SHELF + ("middle_col", "roof_col")[tier]
        self.hits["bilateral_book"] += int(self.pinch(BOOK))
        self.hits["roof_contacts"] += int(
            any((self.touch(roof, BOOK), self.touch(roof, ARM)))
        )
        self.hits["shelf_robot_contacts"] += int(self.touch(SHELF, ARM))
        self.hits["wrist_cam_contacts"] += int(self.touch(SHELF, CAM))
        self.hits["neighbor_contacts"] += int(
            self.touch(BOOK, SHELF + "book_fixed")
        )
        free = self.touch(BOOK, floor) and not self.touch(BOOK, ARM)
        self.stable = self.stable + 1 if free else 0


BLOCK = "/BlockBase/Collision/"
DOOR = "/Leaf/Collision/"
CASE = "/Case/Collision/"


class Cabinet(Contacts):
    def __init__(self):
        super().__init__()
        self.clear_frames = 0
        self.peak_angle = 0.

    def after(self, ctx):
        art = ctx.scene["cabinet"]
        self.hinge = list(art.joint_names).index("SideHinge")
        angle = float(art.data.joint_pos.torch[ctx.env_id, self.hinge])
        self.peak_angle = max(self.peak_angle, np.degrees(angle))
        self.hits["bilateral_bar"] += int(self.pinch(DOOR + "grip_col"))
        self.hits["bilateral_cube"] += int(self.pinch(BLOCK))
        self.hits["pull_cam_door"] += int(
            self.touch(CAM, DOOR) or self.touch(CAM, CASE + "roof_col")
        )
        if self.hits["bilateral_cube"]:
            self.routing()
        supported = self.touch(BLOCK, CASE + "floor_col")
        clear = supported and not self.touch(BLOCK, ARM)
        self.clear_frames = self.clear_frames + 1 if clear else 0

    def routing(self):
        obstacles = [DOOR] + [
            CASE + part + "_col" for part in ("roof", "left", "right", "back")
        ]
        self.hits["routing_collisions"] += int(any(
            self.touch(body, obstacle)
            for body in (ARM, CAM, BLOCK)
            for obstacle in obstacles
        ))
