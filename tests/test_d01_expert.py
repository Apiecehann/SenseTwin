"""D01 expert waypoint contracts. Does not start a simulator or load a scene."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sensetwin.envs.sim2real_bench import sim26_tasks_3d_single as cubes


class TestD01Expert(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = SimpleNamespace(
            pick_yaw=0.0, place_yaw=math.pi / 2,
            grasp_xy_offset=np.array([0.001, 0.0]), grasp_z_offset=0.0355,
        )
        self.pos = {
            "block_base": np.array([0.44, 0.0, 0.0]),
            "block_mid": np.array([0.44, 0.0, 0.064]),
            "block_top": np.array([0.44, 0.0, 0.104]),
        }
        self.tip = np.array([0.44, 0.001, 0.10])
        for name, replacement in {
            "LimitedArm": lambda c: None,
            "poise_ready_joints": lambda *a: None,
            "obj_pos": lambda c, key: self.pos[key],
            "tcp": lambda c: self.tip.copy(),
        }.items():
            mock = patch.object(cubes, name, replacement)
            mock.start()
            self.addCleanup(mock.stop)
        ctrl = cubes.task_3d_01_stack_blocks_three().controller_factory(ctx)
        self.wps = {w.name: w for w in ctrl.wps}

    def test_half_width_only_changes_on_second_approach(self):
        for name in ("cross_to_top", "hover_top", "descend_top"):
            self.assertEqual(self.wps[name].width, 0.026)
        for name in ("hover_mid", "descend_mid", "release_mid", "clear_mid", "release_top", "retract_hold"):
            self.assertEqual(self.wps[name].width, 0.038)
        for name in ("grasp_mid", "grasp_top", "lift_mid", "lift_top"):
            self.assertEqual(self.wps[name].width, 0.0185)

    def test_zero_slip_and_height(self):
        self.wps["lower_mid_on_base"].on_enter(self.ctx)
        np.testing.assert_allclose(self.wps["lower_mid_on_base"].pos(self.ctx),
                                   [0.44, 0.001, 0.04 + 0.0355 + 0.0012], atol=1e-10)

    def test_planar_norm_cap_and_release(self):
        # Rotated nominal offset is (0, 1) mm. A (6, 8) mm slip must reduce to (3, 4).
        self.tip[:2] = [0.446, 0.009]
        lower = self.wps["lower_mid_on_base"]
        lower.on_enter(self.ctx)
        np.testing.assert_allclose(lower.pos(self.ctx)[:2], [0.443, 0.005], atol=1e-10)
        self.tip[:] = 0
        self.pos["block_mid"][0] += 0.02
        self.pos["block_base"][0] += 0.001
        np.testing.assert_allclose(self.wps["release_mid"].pos(self.ctx)[:2],
                                   [0.444, 0.005], atol=1e-10)

    def test_top_transfer_ignores_old_offset_and_remeasures_on_descent(self):
        self.tip[:2] = [0.442, 0.001]
        self.wps["lower_mid_on_base"].on_enter(self.ctx)
        np.testing.assert_allclose(self.wps["move_top_over_mid"].pos(self.ctx)[:2],
                                   [0.44, 0.001], atol=1e-10)
        self.tip[:2] = [0.439, 0.002]
        self.wps["lower_top_on_mid"].on_enter(self.ctx)
        np.testing.assert_allclose(self.wps["release_top"].pos(self.ctx)[:2],
                                   [0.439, 0.002], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
