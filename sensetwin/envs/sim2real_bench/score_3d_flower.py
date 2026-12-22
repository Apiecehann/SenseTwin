"""D05 contact ticks, stem alignment and unsupported gripper withdrawal."""

import math

import numpy as np

from .d01_motion import pose
from .d05_flower_assets import GRASP_LOCAL, MOUTH_Z, grasp_section
from .score_3d_view import Contacts, snapshot
from .task_pose import obj_pos

ROSE = "/TamanRose/Collision/"
STEM = ROSE + "Stem"
WALL = "/BisqueVase/Collision/Wall"
HAND = "/Robot/"


class Flower(Contacts):
    tolerance = 0.

    def __init__(self):
        super().__init__()
        self.scrapes = self.strikes = self.hand_vase = 0
        self.retract_contacts = self.pinch_ticks = 0
        self.rest_foliage_ticks = self.rest_stem_ticks = 0
        self.leaf_ticks = self.twig_ticks = self.open_leaf_ticks = 0
        self.settle_wall_ticks = self.stable = 0
        self.robot_rose_last = None
        self.support = set()
        self.pick_pinch = self.held_pinch = self.free = False
        self.release_depth = self.upright_clearance = self.max_tip = 0.
        self.release_tilt = 180.
        self.rest = []
        self.entry_error = []
        self.final_samples = []

    def contact(self, ctx, time):
        self.pairs.clear()
        super().contact(ctx, time)
        self.scrapes += int(self.touch(HAND, "/Table"))
        self.hand_vase += int(self.touch(HAND, WALL))
        self.pinch_ticks += int(self.pinch(STEM))
        if ctx.step_idx in range(8, 22):
            self.rest_contacts()
        self.hand_contacts(ctx)
        self.vase_contacts()

    def vase_contacts(self):
        if self.free:
            self.settle_wall_ticks += int(self.touch(ROSE, WALL))
        elif self.upright_clearance > MOUTH_Z:
            self.strikes += int(self.touch(ROSE, WALL))

    def rest_contacts(self):
        self.rest_stem_ticks += int(self.touch(STEM, "/Table"))
        self.rest_foliage_ticks += int(any(
            self.touch(ROSE + part, "/Table")
            for part in ("Leaf", "Twig", "Bloom")
        ))
        self.support.update(
            i for i in range(3) if self.touch(ROSE + f"Bloom{i}", "/Table")
        )

    def hand_contacts(self, ctx):
        leaf = int(self.touch(HAND, ROSE + "Leaf"))
        if self.free:
            self.open_leaf_ticks += leaf
            if self.touch(HAND, ROSE):
                self.robot_rose_last = ctx.step_idx
                self.retract_contacts += 1
        else:
            self.leaf_ticks += leaf
            self.twig_ticks += int(self.touch(HAND, ROSE + "Twig"))

    def state(self, c):
        p, r = pose(c, "rose")
        return p, r.as_matrix()[:, 2]

    def after(self, ctx):
        c = snapshot(ctx)
        p, r = pose(c, "rose")
        d = r.as_matrix()[:, 2]
        if ctx.step_idx in range(8, 22):
            self.rest.append(np.r_[p, d, p + r.apply(GRASP_LOCAL)])
            low = r.apply(grasp_section())[:, 2].min()
            self.surface_clearance = p[2] + low
        depth = MOUTH_Z - p[2]
        entry = p + d * (depth / max(.001, d[2]))
        error = np.linalg.norm((entry - obj_pos(c, "vase"))[:2])
        self.grasp(ctx, p, d, depth, error)
        self.settle(p, d, error)

    def grasp(self, ctx, p, d, depth, error):
        if self.pinch(STEM):
            self.held(ctx, p, d, depth, error)
        elif all((self.held_pinch, not self.touch(HAND, ROSE))):
            self.free = True

    def held(self, ctx, p, d, depth, error):
        self.frames.setdefault("pinch", ctx.step_idx)
        self.pick_pinch |= bool(abs(d[2]) < .5)
        self.max_tip = max(self.max_tip, float(p[2]))
        if d[2] > math.cos(math.radians(3)):
            self.upright_clearance = max(self.upright_clearance, p[2])
        if self.upright_clearance > MOUTH_Z and depth > 0:
            self.entry_error.append(error)
        self.held_pinch = True
        self.release_depth = depth
        self.release_tilt = math.degrees(math.acos(np.clip(d[2], -1, 1)))

    def settle(self, p, d, error):
        if not self.free:
            return
        self.final_samples.append(np.r_[p, d])
        inside = error < .0198 and .005 < p[2] <= MOUTH_Z - .105
        good = inside and d[2] > math.cos(math.radians(15))
        self.stable = self.stable + 1 if good else 0

    def result(self, ctx):
        if not self.rest or not self.final_samples:
            return False, {"bilateral_grasp_steps": self.pinch_ticks}
        evidence = snapshot(ctx, contacts=self, state=self.state, **vars(self))
        return ctx.task.check_success(snapshot(ctx, expert=evidence))
