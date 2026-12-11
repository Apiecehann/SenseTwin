"""7 High-Poly Tactile (GelSight Mini) Tasks — Minimalist Sim2Real v4 (4 Franka+GelSight + 3 ALOHA 2+GelSight)."""
from __future__ import annotations

import math
import numpy as np

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.randomization import (
    EpisodeSpec,
    pose7_from_pos_quat,
    pose7_from_xyzyaw,
    rot2d_xy,
    sample_arm_joint_noise,
    transform_local_pt,
)
from sensetwin.envs.sim2real_bench.servos import aloha_horizontal, aloha_top_down, top_down_franka
from sensetwin.envs.sim2real_bench.task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    FrankaWaypoint,
    FrankaWaypointController,
    euler_quat,
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
    quat_up_z,
    quat_yaw,
    rigid_cfg,
    yaw_quat,
)


# ---------------------------------------------------------------------------
# 8. tac_01_bimanual_cable_sliding (ALOHA 2 + GelSight)
#    JD/Taobao SKU: 绿联 UGREEN 铝合金 USB 3.0 集线器 + 编织 USB-A 数据线
# ---------------------------------------------------------------------------
def _make_cable_sliding_assets() -> tuple[str, str]:
    h = MeshAsset("UsbHub", kinematic=True)
    m_alu = h.mat("ugreen_alu", (0.74, 0.77, 0.82), roughness=0.24, metallic=0.88)
    m_dark = h.mat("port_black", (0.08, 0.09, 0.11), roughness=0.55)
    m_usb3 = h.mat("usb3_blue", (0.08, 0.42, 0.88), roughness=0.35)

    # Minimalist brushed-aluminum desktop USB 3.0 hub with flush front bezel (y=+0.016) so tactile camera housings clear cleanly
    h.add_beveled_box("hub_rear", (0.0, -0.040, 0.0175), (0.098, 0.036, 0.035), m_alu, bevel=0.003)
    h.add_beveled_box("wall_l", (-0.035, -0.003, 0.0175), (0.032, 0.038, 0.035), m_alu, bevel=0.0025)
    h.add_beveled_box("wall_r", (0.035, -0.003, 0.0175), (0.032, 0.038, 0.035), m_alu, bevel=0.0025)
    h.add_beveled_box("port_floor", (0.0, -0.003, 0.0015), (0.040, 0.038, 0.003), m_dark, bevel=0.0006)
    h.add_beveled_box("port_roof", (0.0, -0.003, 0.0330), (0.040, 0.038, 0.004), m_alu, bevel=0.0008)
    h.add_beveled_box("usb3_tongue", (0.0, -0.014, 0.019), (0.014, 0.010, 0.003), m_usb3, bevel=0.0005)

    h.add_col_box("col_rear", (0.0, -0.040, 0.0175), (0.098, 0.036, 0.035))
    h.add_col_box("col_wl", (-0.035, -0.003, 0.0175), (0.032, 0.038, 0.035))
    h.add_col_box("col_wr", (0.035, -0.003, 0.0175), (0.032, 0.038, 0.035))
    h.add_col_box("col_fl", (0.0, -0.003, 0.0015), (0.040, 0.038, 0.003))
    h.add_col_box("col_rf", (0.0, -0.003, 0.0330), (0.040, 0.038, 0.004))
    hub_usd = h.export("tac_01_usb_hub")

    c = MeshAsset("UsbCablePlug", mass_kg=0.055)
    c.set_friction(1.25, 1.10, 0.02)
    m_braid = c.mat("cable_braid", (0.12, 0.13, 0.16), roughness=0.72, preset="cloth", tint_color=(0.20, 0.22, 0.26), uv_scale=(3.0, 3.0))
    m_plug = c.mat("plug_body", (0.18, 0.20, 0.24), roughness=0.40, metallic=0.25)
    m_metal = c.mat("usb_metal", (0.86, 0.88, 0.92), roughness=0.16, metallic=0.94)

    c.add_beveled_box("usb_tongue", (0.0, -0.068, 0.0), (0.014, 0.046, 0.009), m_metal, bevel=0.0012)
    c.add_beveled_box("plug_housing", (0.0, -0.021, 0.0), (0.019, 0.048, 0.014), m_plug, bevel=0.0022)
    cable_pts = [(0.0, 0.004 + 0.088 * (i / 18.0), 0.0) for i in range(19)]
    c.add_tube_sweep("cable_shaft", cable_pts, 0.0046, m_braid, segments=20, cap_ends=True)
    c.add_beveled_box("tail_anchor", (0.0, 0.092, 0.0), (0.014, 0.018, 0.010), m_plug, bevel=0.002)

    c.add_col_box("col_tongue", (0.0, -0.068, 0.0), (0.014, 0.046, 0.009))
    c.add_col_box("col_housing", (0.0, -0.021, 0.0), (0.019, 0.048, 0.014))
    c.add_col_capsule("col_shaft", (0.0, 0.004, 0.0), (0.0, 0.090, 0.0), 0.0042)
    c.add_col_box("col_tail", (0.0, 0.092, 0.0), (0.014, 0.018, 0.010))
    cable_usd = c.export("tac_01_usb_cable_plug")
    return hub_usd, cable_usd


def task_tac_01_bimanual_cable_sliding() -> BenchTaskDef:
    hub_usd, cable_usd = _make_cable_sliding_assets()
    def_hub_pos = (0.44, -0.145, 0.0)
    def_cable_start = (0.44, 0.030, 0.009)

    def entities():
        return {
            "hub": rigid_cfg("UsbHub", hub_usd, def_hub_pos, kinematic=True),
            "cable": rigid_cfg("UsbCablePlug", cable_usd, def_cable_start, linear_damping=0.4, angular_damping=4.0),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        hx = def_hub_pos[0] + float(rng.uniform(-0.024, 0.024))
        hy = def_hub_pos[1] + float(rng.uniform(-0.014, 0.014))
        cx = def_cable_start[0] + float(rng.uniform(-0.022, 0.022))
        cy = def_cable_start[1] + float(rng.uniform(-0.012, 0.014))
        # Randomized starting pinch position along braided cable (18-44mm while preserving >=42mm dual-arm clearance!)
        slide_start_dy = float(rng.uniform(0.018, 0.044))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "hub": pose7_from_xyzyaw(hx, hy, 0.0, 0.0),
                "cable": pose7_from_xyzyaw(cx, cy, 0.009, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "hub_xy": [round(hx, 5), round(hy, 5)],
                "cable_xy": [round(cx, 5), round(cy, 5)],
                "slide_start_dy_m": round(slide_start_dy, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "hub_xy" in spec.params:
            hx, hy = float(spec.params["hub_xy"][0]), float(spec.params["hub_xy"][1])
            cx, cy = float(spec.params["cable_xy"][0]), float(spec.params["cable_xy"][1])
            sdy = float(spec.params.get("slide_start_dy_m", 0.034))
        else:
            hx, hy = def_hub_pos[0], def_hub_pos[1]
            cx, cy = def_cable_start[0], def_cable_start[1]
            sdy = 0.034
        return (hx, hy, 0.0), (cx, cy), sdy

    def factory(ctx):
        hub_pos, cable_xy, slide_start_dy = _spec_params(ctx)
        ctx.slid_along_cable = False
        rl = aloha_top_down("left", yaw=0.0, pitch=-0.22, device=ctx.device)
        rr = aloha_top_down("right", yaw=0.0, pitch=-0.22, device=ctx.device)
        # Fixed world anchor for the left hand so it actually anchors the cable tail stationary while right hand slides!
        l_anchor = (cable_xy[0], cable_xy[1] + 0.090, 0.0115)

        def on_slide(c, _k):
            c.slid_along_cable = True
            c.custom_activity = 0.60
            c.custom_speed = 0.12

        wps = [
            BimanualWaypoint(
                "approach_cable",
                (cable_xy[0], cable_xy[1] + 0.090, 0.095), rl, 0.036,
                (cable_xy[0], cable_xy[1] + slide_start_dy, 0.095), rr, 0.036,
                max_steps=58, speed=0.020,
            ),
            BimanualWaypoint(
                "descend_cable",
                l_anchor, rl, 0.036,
                (cable_xy[0], cable_xy[1] + slide_start_dy, 0.0115), rr, 0.036,
                tol=0.008, max_steps=46, speed=0.013,
            ),
            BimanualWaypoint(
                "left_anchor_right_light_pinch",
                l_anchor, rl, 0.0032,
                (cable_xy[0], cable_xy[1] + slide_start_dy, 0.0115), rr, 0.0072,
                dwell=10, max_steps=18, speed=0.008,
                on_enter=lambda c: c.emit(0.006, "cable_pinch"),
            ),
            # Slide lightly along 8.4mm braided shaft until tactile bump against 19mm plug shoulder (y_local=+0.005) — NEVER force narrow jaws into housing!
            BimanualWaypoint(
                "slide_to_plug_shoulder",
                l_anchor, rl, 0.0032,
                (cable_xy[0], cable_xy[1] + 0.006, 0.0115), rr, 0.0072,
                tol=0.006, dwell=4, max_steps=42, speed=0.008,
                on_step=on_slide,
                on_exit=lambda c: c.emit(0.012, "shoulder_stop_bump"),
            ),
            # Open right jaws FULLY wide (0.036 = 72mm gap around 19mm plug) FIRST while stationary at the shoulder, then step cleanly onto flat plug housing (y_local=-0.014)
            BimanualWaypoint(
                "open_at_shoulder",
                l_anchor, rl, 0.0032,
                (cable_xy[0], cable_xy[1] + 0.008, 0.013), rr, 0.036,
                tol=0.008, dwell=10, max_steps=14, speed=0.008,
            ),
            BimanualWaypoint(
                "step_onto_plug_housing",
                l_anchor, rl, 0.0032,
                lambda c: np.array([obj_pos(c, "cable")[0], obj_pos(c, "cable")[1] - 0.014, 0.0115]), rr, 0.036,
                tol=0.005, dwell=2, max_steps=18, speed=0.010,
            ),
            BimanualWaypoint(
                "firm_grasp_plug_release_tail",
                l_anchor, rl, 0.036,
                lambda c: np.array([obj_pos(c, "cable")[0], obj_pos(c, "cable")[1] - 0.014, 0.0115]), rr, 0.0042,
                dwell=14, max_steps=22, speed=0.007,
            ),
            # Lift straight up FIRST at cable XY so the braided tail clears the tabletop before any X translation
            BimanualWaypoint(
                "lift_clear_cable",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                lambda c: np.array([obj_pos(c, "cable")[0], obj_pos(c, "cable")[1] - 0.014, 0.034]), rr, 0.0042,
                tol=0.008, max_steps=24, speed=0.012, ori_weight=0.45,
            ),
            BimanualWaypoint(
                "move_in_front_of_port",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.142, 0.032), rr, 0.0042,
                tol=0.004, dwell=4, max_steps=38, speed=0.012, ori_weight=0.45,
            ),
            # Balanced plug hangs flat; R_z=0.0215 -> cable_z ~ 0.0155 (housing [0.0085, 0.0225] dead-center inside [0.003, 0.031] hub tunnel!)
            BimanualWaypoint(
                "lift_align_usb_port",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.142, 0.0215), rr, 0.0042,
                tol=0.003, dwell=4, max_steps=28, speed=0.010, ori_weight=0.40,
            ),
            BimanualWaypoint(
                "insert_usb_enter",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.094, 0.0212), rr, 0.0042,
                tol=0.005, dwell=2, max_steps=30, speed=0.009, ori_weight=0.40,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.50),
            ),
            BimanualWaypoint(
                "insert_usb_plug",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.050, 0.0210), rr, 0.0042,
                tol=0.006, dwell=6, max_steps=42, speed=0.008, ori_weight=0.40,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.50),
                on_exit=lambda c: c.emit(0.022, "usb_dock_click"),
            ),
            BimanualWaypoint(
                "release_plug",
                (hub_pos[0], 0.18, 0.14), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.050, 0.0210), rr, 0.036,
                dwell=10, max_steps=16, speed=0.007, ori_weight=0.40,
            ),
            BimanualWaypoint(
                "retract",
                (hub_pos[0], 0.20, 0.18), rl, 0.036,
                (hub_pos[0], hub_pos[1] + 0.072, 0.16), rr, 0.036,
                dwell=10, max_steps=32, speed=0.014,
            ),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        hub_pos, _, sdy = _spec_params(ctx)
        p = obj_pos(ctx, "cable")
        ok = ctx.slid_along_cable and (p[1] < hub_pos[1] + 0.085) and (abs(p[0] - hub_pos[0]) < 0.035) and (p[2] < 0.055)
        return ok, {"final_cable_pos": p.round(4).tolist(), "hub_xy": [round(hub_pos[0], 4), round(hub_pos[1], 4)], "slide_start_dy_m": round(sdy, 4), "slid_along_cable": ctx.slid_along_cable}

    return BenchTaskDef(
        task_id="tac_01_bimanual_cable_sliding",
        modality="tactile",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Cable Sliding to Plug Shoulder & UGREEN USB Hub Insertion",
        title_zh="双臂沿编织数据线滑移至插头肩部并插入铝合金 USB 集线器",
        duration_s=12.6,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="scrape",
            prompt="Two robotic grippers slide along a braided USB cable to the plug shoulder and click the metallic USB connector cleanly into an aluminum hub.",
            mass_kg=0.09,
        ),
        contact_pairs=[
            ("cable_hub", ("UsbCablePlug",), ("UsbHub",)),
            ("cable_table", ("UsbCablePlug",), ("Table",)),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, -0.02, 0.10),
        camera_fov=50.0,
    )


# ---------------------------------------------------------------------------
# 9. tac_02_hdmi_insertion (Franka + GelSight) — Minimalist Aluminum HDMI Dock & Gold Plug
#    JD/Taobao SKU: 绿联 HDMI 桌面母座盒 + 镀金 HDMI 公头短线
# ---------------------------------------------------------------------------
def _make_hdmi_assets() -> tuple[str, str]:
    d = MeshAsset("HdmiDock", kinematic=True)
    m_body = d.mat("dock_gunmetal", (0.16, 0.17, 0.20), roughness=0.34, metallic=0.65)
    m_bezel = d.mat("hdmi_bezel", (0.80, 0.82, 0.86), roughness=0.18, metallic=0.92)

    d.add_beveled_box("dock_rear", (0.056, 0.0, 0.019), (0.036, 0.112, 0.038), m_body, bevel=0.003)
    d.add_beveled_box("port_left", (0.012, 0.037, 0.019), (0.052, 0.038, 0.038), m_body, bevel=0.0025)
    d.add_beveled_box("port_right", (0.012, -0.037, 0.019), (0.052, 0.038, 0.038), m_body, bevel=0.0025)
    d.add_beveled_box("port_floor", (0.012, 0.0, 0.003), (0.052, 0.038, 0.006), m_bezel, bevel=0.0008)
    d.add_beveled_box("port_roof", (0.012, 0.0, 0.036), (0.052, 0.038, 0.004), m_bezel, bevel=0.0008)

    d.add_col_box("col_rear", (0.056, 0.0, 0.019), (0.036, 0.112, 0.038))
    d.add_col_box("col_pl", (0.012, 0.037, 0.019), (0.052, 0.038, 0.038))
    d.add_col_box("col_pr", (0.012, -0.037, 0.019), (0.052, 0.038, 0.038))
    d.add_col_box("col_fl", (0.012, 0.0, 0.003), (0.052, 0.038, 0.006))
    d.add_col_box("col_rf", (0.012, 0.0, 0.036), (0.052, 0.038, 0.004))
    dock_usd = d.export("tac_02_hdmi_dock")

    p = MeshAsset("HdmiPlug", mass_kg=0.045)
    p.set_friction(1.65, 1.50, 0.03)
    m_boot = p.mat("hdmi_boot", (0.12, 0.13, 0.16), roughness=0.48)
    m_gold = p.mat("hdmi_gold", (0.94, 0.76, 0.22), roughness=0.16, metallic=0.95)

    p.add_beveled_box("boot", (-0.006, 0.0, 0.0), (0.052, 0.022, 0.024), m_boot, bevel=0.003)
    p.add_beveled_box("gold_tip", (0.043, 0.0, 0.0), (0.046, 0.016, 0.009), m_gold, bevel=0.0014)
    p.add_tube_sweep("tail_cable", [(-0.030, 0.0, 0.0), (-0.056, 0.0, 0.0)], 0.0052, m_boot, segments=20, cap_ends=True)

    p.add_col_box("col_boot", (-0.006, 0.0, 0.0), (0.052, 0.022, 0.024))
    p.add_col_box("col_tip", (0.043, 0.0, 0.0), (0.046, 0.016, 0.009))
    p.add_col_capsule("col_tail", (-0.032, 0.0, 0.0), (-0.052, 0.0, 0.0), 0.005)
    plug_usd = p.export("tac_02_hdmi_plug")
    return dock_usd, plug_usd


def task_tac_02_hdmi_insertion() -> BenchTaskDef:
    dock_usd, plug_usd = _make_hdmi_assets()
    def_dock_pos = (0.57, 0.02, 0.0)
    def_plug_start = (0.39, -0.04, 0.013)

    def entities():
        return {
            "dock": rigid_cfg("HdmiDock", dock_usd, def_dock_pos, kinematic=True),
            "plug": rigid_cfg("HdmiPlug", plug_usd, def_plug_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        dx = def_dock_pos[0] + float(rng.uniform(-0.020, 0.020))
        dy = def_dock_pos[1] + float(rng.uniform(-0.028, 0.028))
        dyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        px = def_plug_start[0] + float(rng.uniform(-0.026, 0.024))
        py = def_plug_start[1] + float(rng.uniform(-0.026, 0.026))
        pyaw = math.radians(float(rng.uniform(-18.0, 18.0)))
        grasp_dx = float(rng.uniform(-0.015, -0.005))
        feel_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        feel_dy = feel_sign * float(rng.uniform(0.0025, 0.0050))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "dock": pose7_from_xyzyaw(dx, dy, 0.0, dyaw),
                "plug": pose7_from_xyzyaw(px, py, 0.013, pyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "dock_xy": [round(dx, 5), round(dy, 5)],
                "dock_yaw_deg": round(math.degrees(dyaw), 3),
                "plug_xy": [round(px, 5), round(py, 5)],
                "plug_yaw_deg": round(math.degrees(pyaw), 3),
                "grasp_dx_m": round(grasp_dx, 4),
                "feel_dy_m": round(feel_dy, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "dock_xy" in spec.params:
            dx, dy = float(spec.params["dock_xy"][0]), float(spec.params["dock_xy"][1])
            dyaw = math.radians(float(spec.params.get("dock_yaw_deg", 0.0)))
            pyaw = math.radians(float(spec.params.get("plug_yaw_deg", 0.0)))
            grasp_dx = float(spec.params.get("grasp_dx_m", -0.010))
            feel_dy = float(spec.params.get("feel_dy_m", 0.003))
        else:
            dx, dy, dyaw, pyaw = def_dock_pos[0], def_dock_pos[1], 0.0, 0.0
            grasp_dx, feel_dy = -0.010, 0.003
        return (dx, dy, 0.0), dyaw, pyaw, grasp_dx, feel_dy

    def factory(ctx):
        dock_pos, dyaw, pyaw, grasp_dx, feel_dy = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=pyaw, device=ctx.device)
        rot_dock = top_down_franka(yaw=dyaw, device=ctx.device)
        gx_w, gy_w = rot2d_xy(pyaw, grasp_dx, 0.0)
        ctx.plug_xy_off = np.array(rot2d_xy(dyaw, grasp_dx, 0.0), dtype=np.float64)

        # GelSight housing bottom extends 16.5mm below tool_pos: z=0.020 clears table by 3.5mm while gripping 20.5mm of the 24mm boot;
        # lifting +5mm to z=0.025 puts plug center at z=0.017 (boot in [0.005, 0.029] -> 5mm roof clearance inside [0.004, 0.034] port!).
        p_pre = np.array(transform_local_pt(dock_pos, dyaw, (-0.104, 0.0, 0.027)), dtype=np.float64)
        p_feel = np.array(transform_local_pt(dock_pos, dyaw, (-0.088, feel_dy, 0.027)), dtype=np.float64)
        p_ctr = np.array(transform_local_pt(dock_pos, dyaw, (-0.088, 0.0, 0.027)), dtype=np.float64)
        p_ins = np.array(transform_local_pt(dock_pos, dyaw, (-0.048, 0.0, 0.027)), dtype=np.float64)
        p_ret = np.array(transform_local_pt(dock_pos, dyaw, (-0.105, 0.0, 0.160)), dtype=np.float64)

        def cal_plug(c):
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            pp = obj_pos(c, "plug")
            c.plug_xy_off = np.clip(tp[:2] - pp[:2], -0.030, 0.030)

        wps = [
            FrankaWaypoint("hover_plug", lambda c: obj_pos(c, "plug") + np.array([gx_w, gy_w, 0.10]), rot_pick, 0.036, ori_tol=0.07, max_steps=42),
            FrankaWaypoint("descend_plug", lambda c: np.array([obj_pos(c, "plug")[0] + gx_w, obj_pos(c, "plug")[1] + gy_w, 0.022]), rot_pick, 0.036, tol=0.005, max_steps=38, speed=0.012),
            FrankaWaypoint(
                "grasp_plug", lambda c: np.array([obj_pos(c, "plug")[0] + gx_w, obj_pos(c, "plug")[1] + gy_w, 0.022]), rot_pick, 0.0032,
                dwell=16, max_steps=24, speed=0.006, on_enter=lambda c: c.emit(0.006, "grip_hdmi"),
            ),
            FrankaWaypoint("lift_clear_plug", lambda c: np.array([obj_pos(c, "plug")[0] + gx_w, obj_pos(c, "plug")[1] + gy_w, 0.078]), rot_dock, 0.0032, tol=0.012, ori_tol=0.08, max_steps=32, speed=0.014, ori_weight=0.65),
            FrankaWaypoint("lift_align_bezel", lambda c: (p_pre[0] + c.plug_xy_off[0], p_pre[1] + c.plug_xy_off[1], 0.027), rot_dock, 0.0032, tol=0.007, ori_tol=0.06, dwell=4, max_steps=44, speed=0.012, ori_weight=0.65, on_enter=cal_plug),
            FrankaWaypoint(
                "tactile_bezel_feel", lambda c: (p_feel[0] + c.plug_xy_off[0], p_feel[1] + c.plug_xy_off[1], 0.027), rot_dock, 0.0032, tol=0.007, dwell=4, max_steps=24, speed=0.007, ori_weight=0.65,
                on_enter=lambda c: c.emit(0.009, "bezel_touch"),
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.45),
            ),
            FrankaWaypoint("center_slot", lambda c: (p_ctr[0] + c.plug_xy_off[0], p_ctr[1] + c.plug_xy_off[1], 0.027), rot_dock, 0.0032, tol=0.005, dwell=4, max_steps=22, speed=0.006, ori_weight=0.65),
            FrankaWaypoint(
                "insert_hdmi", lambda c: (p_ins[0] + c.plug_xy_off[0], p_ins[1] + c.plug_xy_off[1], 0.027), rot_dock, 0.0032, tol=0.007, dwell=8, max_steps=56, speed=0.007, ori_weight=0.65,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.65) or setattr(c, "custom_speed", 0.08),
                on_exit=lambda c: c.emit(0.022, "hdmi_seat_click"),
            ),
            FrankaWaypoint("release_hdmi", lambda c: (p_ins[0] + c.plug_xy_off[0], p_ins[1] + c.plug_xy_off[1], 0.027), rot_dock, 0.038, dwell=10, max_steps=16, speed=0.006),
            FrankaWaypoint("retract", tuple(p_ret.tolist()), rot_dock, 0.038, dwell=12, max_steps=38, speed=0.015),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        dock_pos, dyaw, _, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "plug")
        dx, dy = p[0] - dock_pos[0], p[1] - dock_pos[1]
        loc_x, loc_y = rot2d_xy(-dyaw, dx, dy)
        ok = (loc_x > -0.075) and (abs(loc_y) < 0.026) and (0.005 < p[2] < 0.045)
        return ok, {"final_hdmi_pos": p.round(4).tolist(), "dock_local_xy": [round(loc_x, 4), round(loc_y, 4)]}

    return BenchTaskDef(
        task_id="tac_02_hdmi_insertion",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Horizontal Tight HDMI Connector Insertion",
        title_zh="水平精密 HDMI 接口触觉盲插对接",
        duration_s=10.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="scrape",
            prompt="A robotic gripper with tactile fingers feels a brushed metallic HDMI bezel with a gold-plated plug, aligns it, and slides it tightly into the port with a click.",
            mass_kg=0.08,
        ),
        contact_pairs=[
            ("hdmi_dock", ("HdmiPlug",), ("HdmiDock",)),
            ("hdmi_table", ("HdmiPlug",), ("Table",)),
        ],
        camera_eye=(1.14, -0.46, 0.48),
        camera_lookat=(0.48, 0.0, 0.06),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 10. tac_03_paper_cup_lift (Franka + GelSight) — Lidded Paper Cup (3 Hidden Mass Variants!) + Pure White Saucer
#     JD/Taobao SKU: 250ml 一次性带盖热饮纸杯（35g 空 / 90g 半满 / 150g 满杯，视觉完全一致！）+ 宜家纯白陶瓷杯碟
# ---------------------------------------------------------------------------
PAPER_CUP_MASSES = (0.035, 0.090, 0.150)
PAPER_CUP_GRIP_WIDTHS = (0.0242, 0.0235, 0.0226)
_PAPER_CUP_CACHE: dict[int, tuple[str, str]] = {}


def _make_paper_cup_assets(variant_id: int = 0) -> tuple[str, str]:
    vid = int(variant_id) % len(PAPER_CUP_MASSES)
    if vid in _PAPER_CUP_CACHE:
        return _PAPER_CUP_CACHE[vid]
    mass_kg = PAPER_CUP_MASSES[vid]

    c = MeshAsset("PaperCup", mass_kg=mass_kg)
    c.set_friction(1.18, 1.05, 0.01)
    m_paper = c.mat("paper_white", (0.95, 0.94, 0.90), roughness=0.76)
    m_sleeve = c.mat("kraft_sleeve", (0.74, 0.56, 0.36), roughness=0.84, preset="oak", tint_color=(0.86, 0.72, 0.52), uv_scale=(2.0, 2.0))
    m_lid = c.mat("coffee_lid_white", (0.96, 0.96, 0.95), roughness=0.45, clearcoat=0.15)

    cup_prof = [
        (0.0, 0.002), (0.023, 0.002), (0.0252, 0.004), (0.0262, 0.086),
        (0.0282, 0.0875), (0.0276, 0.0895), (0.0246, 0.0890), (0.0235, 0.086),
        (0.0222, 0.009), (0.0, 0.009),
    ]
    c.add_lathe("cup_mesh", cup_prof, m_paper, segments=64)
    c.add_lathe(
        "kraft_sleeve",
        [(0.0265, 0.029), (0.0272, 0.030), (0.0275, 0.062), (0.0268, 0.063)],
        m_sleeve, segments=64,
    )
    # Opaque snap-on takeaway coffee lid so empty/half/full mass variants are 100% visually indistinguishable!
    lid_prof = [
        (0.0284, 0.085), (0.0288, 0.089), (0.0278, 0.092),
        (0.0250, 0.094), (0.0242, 0.098), (0.0190, 0.0985), (0.0, 0.0965),
    ]
    c.add_lathe("coffee_lid", lid_prof, m_lid, segments=64)
    c.add_col_hollow_wedges("cup_col", 0.044, 0.0255, 0.0262, 0.088, wall=0.0032, segments=16, closed_bottom=True, bottom_thickness=0.010)
    c.add_col_cylinder("col_lid", (0.0, 0.0, 0.092), 0.0275, 0.008)
    cup_usd = c.export(f"tac_03_paper_cup_v{vid}")

    # Pure minimalist white glazed porcelain saucer (zero decorative gold trim!)
    s = MeshAsset("CeramicSaucer", kinematic=True)
    m_cer = s.mat("saucer_porcelain", (0.95, 0.94, 0.92), roughness=0.14, clearcoat=0.55, clearcoat_roughness=0.08)
    saucer_prof = [
        (0.0, 0.0), (0.038, 0.0), (0.042, 0.003), (0.062, 0.010), (0.063, 0.012),
        (0.060, 0.0125), (0.038, 0.0095), (0.030, 0.0085), (0.0, 0.0085),
    ]
    s.add_lathe("saucer_mesh", saucer_prof, m_cer, segments=64)
    s.add_col_cylinder("col_disc", (0.0, 0.0, 0.005), 0.062, 0.010)
    saucer_usd = s.export("tac_03_saucer")
    _PAPER_CUP_CACHE[vid] = (cup_usd, saucer_usd)
    return cup_usd, saucer_usd


def task_tac_03_paper_cup_lift() -> BenchTaskDef:
    def_cup_start = (0.44, -0.11, 0.002)
    def_saucer_pos = (0.49, 0.11, 0.0)

    def entities_variant(variant_id: int = 0):
        cup_usd, saucer_usd = _make_paper_cup_assets(variant_id)
        return {
            "saucer": rigid_cfg("CeramicSaucer", saucer_usd, def_saucer_pos, kinematic=True),
            "cup": rigid_cfg("PaperCup", cup_usd, def_cup_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(PAPER_CUP_MASSES)
        cx = def_cup_start[0] + float(rng.uniform(-0.032, 0.032))
        cy = def_cup_start[1] + float(rng.uniform(-0.030, 0.030))
        sx = def_saucer_pos[0] + float(rng.uniform(-0.028, 0.028))
        sy = def_saucer_pos[1] + float(rng.uniform(-0.028, 0.028))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "saucer": pose7_from_xyzyaw(sx, sy, 0.0, 0.0),
                "cup": pose7_from_xyzyaw(cx, cy, 0.002, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "hidden_mass_kg": PAPER_CUP_MASSES[vid],
                "cup_xy": [round(cx, 5), round(cy, 5)],
                "saucer_xy": [round(sx, 5), round(sy, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(PAPER_CUP_MASSES) if spec is not None else 0
        if spec is not None and "saucer_xy" in spec.params:
            sx, sy = float(spec.params["saucer_xy"][0]), float(spec.params["saucer_xy"][1])
            cx, cy = float(spec.params["cup_xy"][0]), float(spec.params["cup_xy"][1])
        else:
            sx, sy = def_saucer_pos[0], def_saucer_pos[1]
            cx, cy = def_cup_start[0], def_cup_start[1]
        return vid, PAPER_CUP_MASSES[vid], PAPER_CUP_GRIP_WIDTHS[vid], (cx, cy), (sx, sy, 0.0)

    def factory(ctx):
        _, _, w_grip, cup_xy, saucer_pos = _spec_params(ctx)
        rot = top_down_franka(yaw=0.0, device=ctx.device)
        wps = [
            FrankaWaypoint("hover_cup", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.16]), rot, 0.042, max_steps=45),
            FrankaWaypoint("descend_cup", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.052]), rot, 0.042, tol=0.011, max_steps=42, speed=0.011),
            FrankaWaypoint(
                "gentle_grasp", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.052]), rot, w_grip,
                dwell=14, max_steps=22, speed=0.006,
                on_enter=lambda c: c.emit(0.005, "gentle_paper_pinch"),
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.35),
            ),
            FrankaWaypoint("gentle_lift", (cup_xy[0], cup_xy[1] + 0.01, 0.19), rot, w_grip, tol=0.015, max_steps=45, speed=0.011),
            FrankaWaypoint("transport", (saucer_pos[0], saucer_pos[1], 0.19), rot, w_grip, tol=0.013, max_steps=50, speed=0.012),
            FrankaWaypoint(
                "lower_saucer", (saucer_pos[0], saucer_pos[1], 0.063), rot, w_grip, tol=0.011, dwell=5, max_steps=48, speed=0.008,
                on_exit=lambda c: c.emit(0.012, "cup_on_saucer"),
            ),
            FrankaWaypoint("release", (saucer_pos[0], saucer_pos[1], 0.063), rot, 0.042, dwell=10, max_steps=16, speed=0.006),
            FrankaWaypoint("retract", (saucer_pos[0], saucer_pos[1], 0.21), rot, 0.042, dwell=12, max_steps=38, speed=0.015),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        _, mass_kg, _, _, saucer_pos = _spec_params(ctx)
        p = obj_pos(ctx, "cup")
        up = quat_up_z(obj_quat_xyzw(ctx, "cup"))
        xy = float(np.hypot(p[0] - saucer_pos[0], p[1] - saucer_pos[1]))
        ok = (xy < 0.042) and (p[2] < 0.040) and (up > 0.88)
        return ok, {"hidden_mass_kg": mass_kg, "final_cup_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="tac_03_paper_cup_lift",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Gentle Slip-Safe Lidded Paper Coffee Cup Lift (Hidden Fill Mass)",
        title_zh="轻柔防滑防捏瘪带盖一次性纸杯搬运（隐藏不同液重）",
        duration_s=8.5,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(PAPER_CUP_MASSES),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="cardboard_2",
            mechanism="crumple",
            prompt="A tactile robotic gripper gently pinches a lidded disposable paper coffee cup with a kraft sleeve and places it softly onto a glazed ceramic saucer.",
            mass_kg=0.08,
        ),
        contact_pairs=[
            ("cup_saucer", ("PaperCup",), ("CeramicSaucer",)),
            ("cup_table", ("PaperCup",), ("Table",)),
        ],
        camera_eye=(1.18, -0.32, 0.56),
        camera_lookat=(0.46, 0.0, 0.09),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 11. tac_04_bimanual_cucumber_peel (ALOHA 2 + GelSight) — 3 Cucumber Diameter Variants!
#     JD/Taobao SKU: 楠竹小号菜板 + 生鲜黄瓜（细/中/粗 3 规格）+ 不锈钢 Y 型削皮刀
# ---------------------------------------------------------------------------
CUC_RADII = (0.0170, 0.0185, 0.0205)
_CUC_CACHE: dict[int, tuple[str, str, str, str]] = {}


def _make_cucumber_peel_assets(variant_id: int = 1) -> tuple[str, str, str, str]:
    vid = int(variant_id) % len(CUC_RADII)
    if vid in _CUC_CACHE:
        return _CUC_CACHE[vid]
    r_cuc = CUC_RADII[vid]

    bd = MeshAsset("CuttingBoard", kinematic=True)
    m_bam = bd.mat("bamboo", (0.82, 0.66, 0.42), roughness=0.48, clearcoat=0.14, preset="birch", uv_scale=(1.6, 1.6))
    m_rail = bd.mat("bamboo_dark", (0.62, 0.46, 0.28), roughness=0.52, preset="oak", uv_scale=(1.8, 1.8))
    bd.add_beveled_box("board", (0.0, 0.0, 0.008), (0.20, 0.21, 0.016), m_bam, bevel=0.0035)
    rail_x = r_cuc + 0.0068
    bd.add_beveled_box("rail_px", (rail_x, 0.0, 0.021), (0.008, 0.16, 0.012), m_rail, bevel=0.002)
    bd.add_beveled_box("rail_nx", (-rail_x, 0.0, 0.021), (0.008, 0.16, 0.012), m_rail, bevel=0.002)
    bd.add_beveled_box("peeler_rest", (0.0, -0.185, 0.008), (0.096, 0.106, 0.016), m_bam, bevel=0.003)
    bd.add_col_box("col_board", (0.0, 0.0, 0.008), (0.20, 0.21, 0.016))
    bd.add_col_box("col_rpx", (rail_x, 0.0, 0.021), (0.008, 0.16, 0.012))
    bd.add_col_box("col_rnx", (-rail_x, 0.0, 0.021), (0.008, 0.16, 0.012))
    bd.add_col_box("col_peeler_rest", (0.0, -0.185, 0.008), (0.096, 0.106, 0.016))
    board_usd = bd.export(f"tac_04_cutting_board_v{vid}")

    cu = MeshAsset("Cucumber", mass_kg=0.22)
    m_flesh = cu.mat("cuc_flesh", (0.72, 0.90, 0.58), roughness=0.32, clearcoat=0.25)
    m_skin = cu.mat("cuc_skin", (0.10, 0.38, 0.14), roughness=0.36, clearcoat=0.30)
    sc = r_cuc / 0.0185
    cuc_prof = [
        (0.0, -0.098), (0.010 * sc, -0.096), (0.0165 * sc, -0.088), (0.0185 * sc, -0.072),
        (0.0188 * sc, 0.0), (0.0185 * sc, 0.072), (0.0165 * sc, 0.088), (0.010 * sc, 0.096), (0.0, 0.098),
    ]
    cu.add_lathe("cuc_body", cuc_prof, m_flesh, segments=48, euler_deg=(90.0, 0.0, 0.0))
    cu.add_lathe("cuc_end_p", [(0.0186 * sc, 0.068), (0.0168 * sc, 0.088), (0.010 * sc, 0.096), (0.0, 0.0985)], m_skin, segments=48, euler_deg=(90.0, 0.0, 0.0))
    cu.add_lathe("cuc_end_n", [(0.0, -0.0985), (0.010 * sc, -0.096), (0.0168 * sc, -0.088), (0.0186 * sc, -0.068)], m_skin, segments=48, euler_deg=(90.0, 0.0, 0.0))
    cu.add_col_capsule("col_cuc", (0.0, -0.082, 0.0), (0.0, 0.082, 0.0), r_cuc)
    cuc_usd = cu.export(f"tac_04_cucumber_v{vid}")

    st = MeshAsset("PeelStrip", mass_kg=0.025)
    st.set_friction(0.35, 0.30, 0.01)
    m_p = st.mat("peel_green", (0.09, 0.38, 0.13), roughness=0.35, clearcoat=0.25)
    st.add_beveled_box("strip", (0.0, 0.0, 0.0), (0.018, 0.056, 0.008), m_p, bevel=0.0018)
    st.add_col_box("col_strip", (0.0, 0.0, 0.0), (0.018, 0.056, 0.008))
    strip_usd = st.export("tac_04_peel_strip_v2")

    pl = MeshAsset("YPeeler", mass_kg=0.055)
    pl.set_friction(1.40, 1.25, 0.02)
    m_handle = pl.mat("peeler_orange", (0.94, 0.42, 0.10), roughness=0.38, clearcoat=0.25)
    m_steel = pl.mat("steel_blade", (0.86, 0.88, 0.92), roughness=0.14, metallic=0.96)
    pl.add_beveled_box("handle", (0.0, -0.025, 0.012), (0.022, 0.085, 0.018), m_handle, bevel=0.0035)
    pl.add_tube_sweep("yoke_l", [(0.0, 0.014, 0.011), (0.020, 0.022, 0.008), (0.021, 0.038, 0.005)], 0.0036, m_steel, segments=16)
    pl.add_tube_sweep("yoke_r", [(0.0, 0.014, 0.011), (-0.020, 0.022, 0.008), (-0.021, 0.038, 0.005)], 0.0036, m_steel, segments=16)
    pl.add_beveled_box("blade", (0.0, 0.038, 0.005), (0.044, 0.008, 0.006), m_steel, bevel=0.001)
    pl.add_col_box("col_handle", (0.0, -0.025, 0.015), (0.022, 0.085, 0.014))
    pl.add_col_box("col_arm_l", (0.020, 0.026, 0.012), (0.006, 0.028, 0.008))
    pl.add_col_box("col_arm_r", (-0.020, 0.026, 0.012), (0.006, 0.028, 0.008))
    pl.add_col_box("col_blade", (0.0, 0.038, 0.005), (0.044, 0.008, 0.008))
    peeler_usd = pl.export("tac_04_y_peeler_v2")
    _CUC_CACHE[vid] = (board_usd, cuc_usd, strip_usd, peeler_usd)
    return board_usd, cuc_usd, strip_usd, peeler_usd


def task_tac_04_bimanual_cucumber_peel() -> BenchTaskDef:
    def_board_pos = (0.44, 0.04, 0.0)

    def entities_variant(variant_id: int = 1):
        vid = int(variant_id) % len(CUC_RADII)
        r_cuc = CUC_RADII[vid]
        board_usd, cuc_usd, strip_usd, peeler_usd = _make_cucumber_peel_assets(vid)
        cuc_z = 0.0165 + r_cuc
        peel_z = cuc_z + r_cuc + 0.0042
        return {
            "board": rigid_cfg("CuttingBoard", board_usd, def_board_pos, kinematic=True),
            "cucumber": rigid_cfg("Cucumber", cuc_usd, (def_board_pos[0], def_board_pos[1], cuc_z)),
            "peel_1": rigid_cfg("PeelStrip1", strip_usd, (def_board_pos[0], def_board_pos[1], peel_z), linear_damping=0.8, angular_damping=0.001),
            "peel_2": rigid_cfg("PeelStrip2", strip_usd, (def_board_pos[0], def_board_pos[1] - 0.060, peel_z), linear_damping=0.8, angular_damping=0.001),
            "peeler": rigid_cfg("YPeeler", peeler_usd, (def_board_pos[0], def_board_pos[1] - 0.180, 0.018)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(CUC_RADII)
        r_cuc = CUC_RADII[vid]
        bx = def_board_pos[0] + float(rng.uniform(-0.018, 0.018))
        by = def_board_pos[1] + float(rng.uniform(-0.012, 0.012))
        cuc_dy = float(rng.uniform(-0.010, 0.010))
        cuc_z = 0.0165 + r_cuc
        peel_z = cuc_z + r_cuc + 0.0042
        px = bx + float(rng.uniform(-0.014, 0.014))
        py = by - 0.180 + float(rng.uniform(-0.010, 0.010))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "board": pose7_from_xyzyaw(bx, by, 0.0, 0.0),
                "cucumber": pose7_from_xyzyaw(bx, by + cuc_dy, cuc_z, 0.0),
                "peel_1": pose7_from_xyzyaw(bx, by + cuc_dy, peel_z, 0.0),
                "peel_2": pose7_from_xyzyaw(bx, by + cuc_dy - 0.060, peel_z, 0.0),
                "peeler": pose7_from_xyzyaw(px, py, 0.018, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "cuc_radius_m": r_cuc,
                "board_xy": [round(bx, 5), round(by, 5)],
                "cuc_xy": [round(bx, 5), round(by + cuc_dy, 5)],
                "peel_z_m": round(peel_z, 5),
                "peeler_xy": [round(px, 5), round(py, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(CUC_RADII) if spec is not None else 1
        r_cuc = CUC_RADII[vid]
        if spec is not None and "cuc_xy" in spec.params:
            cx, cy = float(spec.params["cuc_xy"][0]), float(spec.params["cuc_xy"][1])
            px, py = float(spec.params["peeler_xy"][0]), float(spec.params["peeler_xy"][1])
        else:
            cx, cy = def_board_pos[0], def_board_pos[1]
            px, py = def_board_pos[0], def_board_pos[1] - 0.180
        cuc_z = 0.0165 + r_cuc
        peel_z = cuc_z + r_cuc + 0.0042
        return r_cuc, (cx, cy, cuc_z), peel_z, (px, py)

    def factory(ctx):
        r_cuc, cuc_pos, peel_z, peeler_xy = _spec_params(ctx)
        rl = aloha_top_down("left", yaw=0.0, pitch=-0.22, device=ctx.device)
        rr = aloha_top_down("right", yaw=0.0, pitch=-0.22, device=ctx.device)
        l_pin = (cuc_pos[0], cuc_pos[1] + 0.072, cuc_pos[2] + 0.011)
        # Peeler is grasped flat off peeler_rest, so blade bottom (z_local=+0.001) sits ~13mm below rr tool_pos (grasp z_local=+0.014).
        # Setting z_peel = peel_z + 0.0105 puts blade bottom ~1.7mm ABOVE cucumber top and squarely across both 8mm PeelStrips!
        z_peel = peel_z + 0.0105

        def on_peel(c, _k):
            c.custom_activity = 0.72
            c.custom_speed = 0.14

        # YPeeler handle half-width=11mm; 8.5mm finger_pos gives crisp 2.5mm squeeze with zero rigid-body over-compression!
        peel_grip = 0.0085
        pin_grip = max(0.0155, r_cuc - 0.0015)
        wps = [
            BimanualWaypoint(
                "approach_pin_and_peeler",
                (cuc_pos[0], cuc_pos[1] + 0.072, 0.13), rl, 0.038,
                lambda c: obj_pos(c, "peeler") + np.array([0, -0.025, 0.11]), rr, 0.038,
                tol=0.010, max_steps=58, speed=0.020,
            ),
            BimanualWaypoint(
                "descend_both",
                l_pin, rl, min(0.036, r_cuc + 0.010),
                lambda c: obj_pos(c, "peeler") + np.array([0, -0.025, 0.014]), rr, 0.038,
                tol=0.009, max_steps=48, speed=0.012,
            ),
            BimanualWaypoint(
                "pin_and_grasp_peeler",
                l_pin, rl, pin_grip,
                lambda c: obj_pos(c, "peeler") + np.array([0, -0.025, 0.014]), rr, peel_grip,
                dwell=14, max_steps=22, speed=0.006,
                on_enter=lambda c: c.emit(0.007, "pin_cucumber"),
            ),
            BimanualWaypoint(
                "lift_peeler_vertical",
                l_pin, rl, pin_grip,
                (peeler_xy[0], peeler_xy[1] - 0.025, 0.128), rr, peel_grip,
                tol=0.014, max_steps=38, speed=0.012,
            ),
            BimanualWaypoint(
                "lift_peeler_over_top",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.026, 0.124), rr, peel_grip,
                tol=0.015, max_steps=45, speed=0.013,
            ),
            # Blade is +63mm in +Y from rr grasp -> rr at cuc_y-0.026 starts blade at cuc_y+0.037 (35mm clear of rl fingers, 9mm ahead of peel_1!)
            BimanualWaypoint(
                "engage_blade_start",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.026, z_peel), rr, peel_grip,
                tol=0.010, max_steps=32, speed=0.010,
                on_exit=lambda c: c.emit(0.010, "blade_engage"),
            ),
            BimanualWaypoint(
                "peel_stroke_1",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.175, z_peel), rr, peel_grip,
                tol=0.014, dwell=4, max_steps=54, speed=0.009,
                on_step=on_peel,
                on_exit=lambda c: c.emit(0.008, "peel_strip_detach"),
            ),
            # Lift straight up FIRST before moving back over the cucumber so the 44mm blade never hooks & flips the peeler!
            BimanualWaypoint(
                "lift_clear_after_stroke_1",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.175, 0.135), rr, peel_grip,
                tol=0.014, max_steps=26, speed=0.013,
            ),
            BimanualWaypoint(
                "lift_for_second_pass",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.065, 0.132), rr, peel_grip,
                tol=0.014, max_steps=28, speed=0.013,
            ),
            BimanualWaypoint(
                "engage_second_pass",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.065, z_peel), rr, peel_grip,
                tol=0.010, max_steps=26, speed=0.010,
            ),
            BimanualWaypoint(
                "peel_stroke_2",
                l_pin, rl, pin_grip,
                (cuc_pos[0], cuc_pos[1] - 0.175, z_peel), rr, peel_grip,
                tol=0.014, dwell=4, max_steps=40, speed=0.009,
                on_step=on_peel,
            ),
            BimanualWaypoint(
                "finish_lift",
                (cuc_pos[0], cuc_pos[1] + 0.10, 0.14), rl, 0.036,
                (cuc_pos[0], cuc_pos[1] - 0.175, 0.14), rr, peel_grip,
                dwell=12, max_steps=35, speed=0.013,
            ),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        r_cuc, cuc_pos, peel_z, _ = _spec_params(ctx)
        s1_start = np.array([cuc_pos[0], cuc_pos[1], peel_z], dtype=np.float64)
        s2_start = np.array([cuc_pos[0], cuc_pos[1] - 0.060, peel_z], dtype=np.float64)
        p1 = obj_pos(ctx, "peel_1")
        p2 = obj_pos(ctx, "peel_2")
        pc = obj_pos(ctx, "cucumber")
        d1 = float(np.linalg.norm(p1 - s1_start))
        d2 = float(np.linalg.norm(p2 - s2_start))
        cuc_shift = float(np.hypot(pc[0] - cuc_pos[0], pc[1] - cuc_pos[1]))
        ok = (max(d1, d2) > 0.030) and (cuc_shift < 0.09)
        return ok, {"cuc_r_m": r_cuc, "peel1_disp_m": round(d1, 4), "peel2_disp_m": round(d2, 4), "cucumber_shift_m": round(cuc_shift, 4)}

    return BenchTaskDef(
        task_id="tac_04_bimanual_cucumber_peel",
        modality="tactile",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Cucumber Pinning & Curved Contour Peeling",
        title_zh="双臂在楠竹菜板上按稳不同粗细黄瓜并持 Y 型削皮刀去皮",
        duration_s=13.2,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(CUC_RADII),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_medium_2",
            mechanism="scrape",
            prompt="A stainless kitchen Y-peeler scrapes crisp green peel strips off a cucumber pinned securely on a bamboo cutting board.",
            mass_kg=0.10,
            texture_cutoff_hz=11000.0,
        ),
        contact_pairs=[
            ("peeler_peel", ("YPeeler",), ("PeelStrip1", "PeelStrip2", "Cucumber")),
            ("peel_board", ("PeelStrip1", "PeelStrip2"), ("CuttingBoard",)),
        ],
        camera_eye=(1.30, 0.0, 0.58),
        camera_lookat=(0.44, 0.0, 0.09),
        camera_fov=50.0,
    )


# ---------------------------------------------------------------------------
# 12. tac_05_pencil_sharpener (Franka + GelSight) — Deli Desktop Sharpener + Hex Pencil (Random 2D Tilt!)
#     JD/Taobao SKU: 得力 0712 立式桌面卷笔刀 + 中华/得力 HB 六角铅笔 + 榉木单孔桌面笔座
# ---------------------------------------------------------------------------
def _make_pencil_sharpener_assets() -> tuple[str, str, str]:
    s = MeshAsset("PencilSharpener", kinematic=True)
    m_blue = s.mat("deli_blue", (0.12, 0.36, 0.78), roughness=0.32, clearcoat=0.35)
    m_metal = s.mat("sharp_chrome", (0.84, 0.86, 0.90), roughness=0.16, metallic=0.92)
    s.add_beveled_box("floor", (0.0, 0.0, 0.005), (0.080, 0.080, 0.010), m_blue, bevel=0.0025)
    for nm, c, sz in (
        ("w_px", (0.028, 0.0, 0.041), (0.024, 0.080, 0.062)),
        ("w_nx", (-0.028, 0.0, 0.041), (0.024, 0.080, 0.062)),
        ("w_py", (0.0, 0.028, 0.041), (0.032, 0.024, 0.062)),
        ("w_ny", (0.0, -0.028, 0.041), (0.032, 0.024, 0.062)),
    ):
        s.add_beveled_box(nm, c, sz, m_blue, bevel=0.0025)
        s.add_col_box(f"col_{nm}", c, sz)
    s.add_col_box("col_floor", (0.0, 0.0, 0.005), (0.080, 0.080, 0.010))
    s.add_lathe("chrome_collar", [(0.016, 0.0715), (0.023, 0.0715), (0.023, 0.075), (0.017, 0.076), (0.016, 0.075)], m_metal, segments=48)
    sharp_usd = s.export("tac_05_sharpener")

    # Beechwood single-cup desktop pen holder (slightly roomier 30 mm bore so pencil leans cleanly up to +/-8 deg in 2D!)
    cr = MeshAsset("PencilStand", kinematic=True)
    cr.set_friction(0.12, 0.10, 0.01)
    m_beech = cr.mat("stand_beech", (0.76, 0.58, 0.38), roughness=0.42, clearcoat=0.20, preset="birch", uv_scale=(1.8, 1.8))
    cr.add_beveled_box("base", (0.0, 0.0, 0.004), (0.062, 0.062, 0.008), m_beech, bevel=0.002)
    for nm, c, sz in (
        ("s_px", (0.021, 0.0, 0.032), (0.012, 0.054, 0.050)),
        ("s_nx", (-0.021, 0.0, 0.032), (0.012, 0.054, 0.050)),
        ("s_py", (0.0, 0.021, 0.032), (0.054, 0.012, 0.050)),
        ("s_ny", (0.0, -0.021, 0.032), (0.054, 0.012, 0.050)),
    ):
        cr.add_beveled_box(nm, c, sz, m_beech, bevel=0.002)
        cr.add_col_box(f"col_{nm}", c, sz)
    cr.add_col_box("col_base", (0.0, 0.0, 0.004), (0.062, 0.062, 0.008))
    stand_usd = cr.export("tac_05_stand")

    p = MeshAsset("YellowPencil", mass_kg=0.032)
    p.set_friction(1.25, 1.15, 0.02)
    m_yel = p.mat("pencil_yellow", (0.96, 0.76, 0.10), roughness=0.30, clearcoat=0.35)
    m_cedar = p.mat("pencil_cedar", (0.82, 0.64, 0.44), roughness=0.62)
    m_fer = p.mat("ferrule_silver", (0.86, 0.88, 0.92), roughness=0.18, metallic=0.94)
    m_era = p.mat("eraser_pink", (0.94, 0.56, 0.62), roughness=0.72)
    m_tip = p.mat("graphite", (0.14, 0.14, 0.16), roughness=0.40)

    p.add_lathe("hex_shaft", [(0.0102, -0.052), (0.0102, 0.053)], m_yel, segments=6)
    p.add_lathe("cedar_cone", [(0.0038, -0.068), (0.0102, -0.052)], m_cedar, segments=24)
    p.add_lathe("graphite_tip", [(0.0, -0.075), (0.0038, -0.068)], m_tip, segments=24)
    p.add_lathe("ferrule", [(0.0096, 0.053), (0.0100, 0.055), (0.0096, 0.059), (0.0100, 0.063), (0.0095, 0.065)], m_fer, segments=32)
    p.add_lathe("eraser", [(0.0092, 0.065), (0.0092, 0.072), (0.0075, 0.0745), (0.0, 0.075)], m_era, segments=32)

    p.add_col_cylinder("col_shaft", (0.0, 0.0, -0.005), 0.0085, 0.118)
    p.add_col_cylinder("col_fer", (0.0, 0.0, 0.059), 0.0090, 0.012)
    p.add_col_cylinder("col_era", (0.0, 0.0, 0.069), 0.0088, 0.010)
    p.add_col_cylinder("col_tip", (0.0, 0.0, -0.068), 0.0048, 0.012)
    pencil_usd = p.export("tac_05_pencil")
    return sharp_usd, stand_usd, pencil_usd


def task_tac_05_pencil_sharpener() -> BenchTaskDef:
    sharp_usd, stand_usd, pencil_usd = _make_pencil_sharpener_assets()
    def_sharp_pos = (0.49, 0.10, 0.0)
    def_stand_pos = (0.44, -0.10, 0.0)
    def_pencil_z = 0.083

    def entities():
        return {
            "sharpener": rigid_cfg("PencilSharpener", sharp_usd, def_sharp_pos, kinematic=True),
            "stand": rigid_cfg("PencilStand", stand_usd, def_stand_pos, kinematic=True),
            "pencil": rigid_cfg("YellowPencil", pencil_usd, (def_stand_pos[0], def_stand_pos[1], def_pencil_z), rot=euler_quat(rx=math.radians(4.5))),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        shx = def_sharp_pos[0] + float(rng.uniform(-0.026, 0.026))
        shy = def_sharp_pos[1] + float(rng.uniform(-0.026, 0.026))
        stx = def_stand_pos[0] + float(rng.uniform(-0.024, 0.024))
        sty = def_stand_pos[1] + float(rng.uniform(-0.024, 0.024))
        rx_deg = float(rng.uniform(-8.0, 8.0))
        ry_deg = float(rng.uniform(-8.0, 8.0))
        pq = euler_quat(rx=math.radians(rx_deg), ry=math.radians(ry_deg))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "sharpener": pose7_from_xyzyaw(shx, shy, 0.0, 0.0),
                "stand": pose7_from_xyzyaw(stx, sty, 0.0, 0.0),
                "pencil": pose7_from_pos_quat((stx, sty, def_pencil_z), pq),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "sharp_xy": [round(shx, 5), round(shy, 5)],
                "stand_xy": [round(stx, 5), round(sty, 5)],
                "tilt_rx_deg": round(rx_deg, 2),
                "tilt_ry_deg": round(ry_deg, 2),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "sharp_xy" in spec.params:
            shx, shy = float(spec.params["sharp_xy"][0]), float(spec.params["sharp_xy"][1])
            stx, sty = float(spec.params["stand_xy"][0]), float(spec.params["stand_xy"][1])
        else:
            shx, shy = def_sharp_pos[0], def_sharp_pos[1]
            stx, sty = def_stand_pos[0], def_stand_pos[1]
        return (shx, shy, 0.0), (stx, sty)

    def factory(ctx):
        sharp_pos, stand_xy = _spec_params(ctx)
        rot_vert = top_down_franka(yaw=0.0, device=ctx.device)
        rot_twist = top_down_franka(yaw=math.radians(24.0), device=ctx.device)
        ctx.rot_grasp_pencil = rot_vert
        ctx.tip_xy_off = np.zeros(2, dtype=np.float64)

        def upper_shaft_w(c, dz_along: float = 0.032) -> np.ndarray:
            return obj_pos(c, "pencil") + quat_rotate_vec(obj_quat_xyzw(c, "pencil"), (0.0, 0.0, dz_along))

        def match_pencil_tilt(c):
            axis = quat_rotate_vec(obj_quat_xyzw(c, "pencil"), (0.0, 0.0, 1.0))
            roll = float(np.clip(math.atan2(-axis[1], axis[2]), -0.45, 0.45))
            pitch = float(np.clip(math.atan2(axis[0], axis[2]), -0.45, 0.45))
            c.rot_grasp_pencil = top_down_franka(yaw=0.0, pitch=pitch, roll=roll, device=c.device)

        def cal_pencil_tip(c):
            tip = obj_pos(c, "pencil") + quat_rotate_vec(obj_quat_xyzw(c, "pencil"), (0.0, 0.0, -0.072))
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            c.tip_xy_off = np.clip(tp[:2] - tip[:2], -0.045, 0.045)

        wps = [
            FrankaWaypoint(
                "hover_pencil", lambda c: upper_shaft_w(c, 0.042) + np.array([0, 0.0, 0.09]),
                lambda c: c.rot_grasp_pencil, 0.036, ori_tol=0.09, dwell=3, max_steps=48, ori_weight=0.65,
                on_enter=match_pencil_tilt,
            ),
            FrankaWaypoint(
                "descend_pencil", lambda c: upper_shaft_w(c, 0.042),
                lambda c: c.rot_grasp_pencil, 0.036, tol=0.006, max_steps=38, speed=0.011, ori_weight=0.60,
            ),
            FrankaWaypoint(
                "grasp_pencil", lambda c: upper_shaft_w(c, 0.042),
                lambda c: c.rot_grasp_pencil, 0.0045,
                dwell=14, max_steps=22, speed=0.006, ori_weight=0.60, on_enter=lambda c: c.emit(0.005, "grip_pencil"),
            ),
            FrankaWaypoint("lift_and_straighten", (stand_xy[0], stand_xy[1] + 0.01, 0.25), rot_vert, 0.0045, tol=0.015, ori_tol=0.07, dwell=5, max_steps=50, speed=0.013, ori_weight=0.70),
            FrankaWaypoint(
                "above_sharpener", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.225]),
                rot_vert, 0.0045, tol=0.008, ori_tol=0.06, dwell=6, max_steps=45, speed=0.011, ori_weight=0.65,
                on_enter=cal_pencil_tip,
                on_exit=cal_pencil_tip,
            ),
            FrankaWaypoint(
                "align_sharpener", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.185]),
                rot_vert, 0.0045, tol=0.004, ori_tol=0.06, dwell=4, max_steps=26, speed=0.009, ori_weight=0.65,
                on_enter=cal_pencil_tip,
            ),
            FrankaWaypoint(
                "insert_sharpener", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.128]),
                rot_vert, 0.0045, tol=0.006, dwell=4, max_steps=42, speed=0.007, ori_weight=0.65,
                on_enter=lambda c: cal_pencil_tip(c) or c.emit(0.010, "sharpener_rim_touch"),
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.55),
            ),
            FrankaWaypoint(
                "sharpen_twist", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.126]),
                rot_twist, 0.0045, tol=0.010, ori_tol=0.10, dwell=10, max_steps=38, speed=0.006,
                ori_weight=0.70, symmetric_jaws=False,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.70) or setattr(c, "custom_speed", 0.10),
                on_enter=lambda c: c.emit(0.012, "wood_shave"),
            ),
            FrankaWaypoint("release_pencil", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.126]), rot_twist, 0.038, dwell=12, max_steps=18, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("retract", lambda c: np.array([sharp_pos[0] + c.tip_xy_off[0], sharp_pos[1] + c.tip_xy_off[1], 0.27]), rot_twist, 0.038, dwell=12, max_steps=35, speed=0.014, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        sharp_pos, _ = _spec_params(ctx)
        p = obj_pos(ctx, "pencil")
        up = abs(quat_up_z(obj_quat_xyzw(ctx, "pencil")))
        xy = float(np.hypot(p[0] - sharp_pos[0], p[1] - sharp_pos[1]))
        ok = (xy < 0.028) and (0.04 < p[2] < 0.115) and (up > 0.80)
        return ok, {"final_pencil_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="tac_05_pencil_sharpener",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Reorient Skewed Hex Pencil & Insert into Deli Desktop Sharpener",
        title_zh="纠偏随机二维倾斜六角铅笔并垂直插入立式卷笔刀",
        duration_s=10.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_medium_2",
            mechanism="scrape",
            prompt="A wooden hexagonal pencil tip touches a metallic desktop sharpener collar and twists smoothly inside the blade.",
            mass_kg=0.05,
        ),
        contact_pairs=[
            ("pencil_sharpener", ("YellowPencil",), ("PencilSharpener",)),
            ("pencil_stand", ("YellowPencil",), ("PencilStand",)),
        ],
        camera_eye=(1.18, -0.32, 0.56),
        camera_lookat=(0.46, 0.0, 0.11),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 13. tac_06_credit_card_pos (Franka + GelSight) — Minimalist USB Magnetic Card Reader + CR80 PVC Card
#     JD/Taobao SKU: 桌面 USB 磁条刷卡器 + CR80 磁条卡 + 透明亚克力单卡座
# ---------------------------------------------------------------------------
def _make_credit_card_pos_assets() -> tuple[str, str, str]:
    # Clean minimalist commercial USB magnetic stripe card reader (no decorative tiny buttons/fake LED screen!)
    p = MeshAsset("PosTerminal", kinematic=True)
    m_pos = p.mat("pos_body", (0.14, 0.15, 0.18), roughness=0.40, clearcoat=0.18)
    m_slot = p.mat("pos_metal", (0.52, 0.55, 0.60), roughness=0.25, metallic=0.82)

    p.add_beveled_box("reader_body", (0.012, 0.0, 0.022), (0.064, 0.155, 0.044), m_pos, bevel=0.004)
    p.add_beveled_box("slot_floor", (-0.031, 0.0, 0.007), (0.024, 0.155, 0.014), m_slot, bevel=0.0015)
    p.add_beveled_box("outer_rail", (-0.048, 0.0, 0.018), (0.012, 0.155, 0.034), m_pos, bevel=0.0025)

    p.add_col_box("col_console", (0.012, 0.0, 0.022), (0.064, 0.155, 0.044))
    p.add_col_box("col_floor", (-0.031, 0.0, 0.007), (0.024, 0.155, 0.014))
    p.add_col_box("col_rail", (-0.048, 0.0, 0.018), (0.012, 0.155, 0.034))
    pos_usd = p.export("tac_06_pos_terminal")

    st = MeshAsset("CardHolder", kinematic=True)
    m_acr = st.mat("acrylic_clear", (0.88, 0.94, 0.98), roughness=0.06, opacity=0.35, clearcoat=1.0, ior=1.49)
    st.add_beveled_box("h_px", (0.009, 0.0, 0.012), (0.010, 0.055, 0.024), m_acr, bevel=0.0018)
    st.add_beveled_box("h_nx", (-0.009, 0.0, 0.012), (0.010, 0.055, 0.024), m_acr, bevel=0.0018)
    st.add_col_box("col_px", (0.009, 0.0, 0.012), (0.010, 0.055, 0.024))
    st.add_col_box("col_nx", (-0.009, 0.0, 0.012), (0.010, 0.055, 0.024))
    holder_usd = st.export("tac_06_card_holder")

    c = MeshAsset("CreditCard", mass_kg=0.022)
    c.set_friction(1.80, 1.50, 0.01)
    m_card = c.mat("card_navy", (0.10, 0.28, 0.68), roughness=0.22, metallic=0.20, clearcoat=0.6)
    m_mag = c.mat("mag_stripe", (0.10, 0.10, 0.12), roughness=0.30)
    c.add_beveled_box("card_body", (0.0, 0.0, 0.0), (0.005, 0.085, 0.054), m_card, bevel=0.001)
    c.add_beveled_box("magstripe", (-0.0028, 0.0, -0.015), (0.001, 0.083, 0.010), m_mag, bevel=0.0002)
    c.add_col_box("col_card", (0.0, 0.0, 0.0), (0.005, 0.085, 0.054))
    card_usd = c.export("tac_06_credit_card")
    return pos_usd, holder_usd, card_usd


def task_tac_06_credit_card_pos() -> BenchTaskDef:
    pos_usd, holder_usd, card_usd = _make_credit_card_pos_assets()
    def_pos_world = (0.51, 0.02, 0.0)
    def_holder_world = (0.48, -0.14, 0.0)
    def_card_z = 0.028

    def entities():
        return {
            "pos": rigid_cfg("PosTerminal", pos_usd, def_pos_world, kinematic=True),
            "holder": rigid_cfg("CardHolder", holder_usd, def_holder_world, kinematic=True),
            "card": rigid_cfg("CreditCard", card_usd, (def_holder_world[0], def_holder_world[1], def_card_z)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        px = def_pos_world[0] + float(rng.uniform(-0.024, 0.024))
        py = def_pos_world[1] + float(rng.uniform(-0.018, 0.018))
        pyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        hx = def_holder_world[0] + float(rng.uniform(-0.024, 0.024))
        hy = def_holder_world[1] + float(rng.uniform(-0.016, 0.014))
        hyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        grasp_dz = float(rng.uniform(-0.003, 0.005))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "pos": pose7_from_xyzyaw(px, py, 0.0, pyaw),
                "holder": pose7_from_xyzyaw(hx, hy, 0.0, hyaw),
                "card": pose7_from_xyzyaw(hx, hy, def_card_z, hyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "pos_xy": [round(px, 5), round(py, 5)],
                "pos_yaw_deg": round(math.degrees(pyaw), 3),
                "holder_xy": [round(hx, 5), round(hy, 5)],
                "holder_yaw_deg": round(math.degrees(hyaw), 3),
                "grasp_dz_m": round(grasp_dz, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "pos_xy" in spec.params:
            px, py = float(spec.params["pos_xy"][0]), float(spec.params["pos_xy"][1])
            pyaw = math.radians(float(spec.params.get("pos_yaw_deg", 0.0)))
            hyaw = math.radians(float(spec.params.get("holder_yaw_deg", 0.0)))
            gdz = float(spec.params.get("grasp_dz_m", 0.0))
        else:
            px, py, pyaw, hyaw, gdz = def_pos_world[0], def_pos_world[1], 0.0, 0.0, 0.0
        return (px, py, 0.0), pyaw, hyaw, gdz

    def factory(ctx):
        pos_w, pyaw, hyaw, gdz = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=math.pi * 0.5 + hyaw, device=ctx.device)
        rot_swipe = top_down_franka(yaw=math.pi * 0.5 + pyaw, device=ctx.device)
        z_sw = 0.066 + gdz

        p_entry = transform_local_pt(pos_w, pyaw, (-0.031, -0.115, z_sw + 0.004))
        p_in = transform_local_pt(pos_w, pyaw, (-0.031, -0.075, z_sw))
        p_out = transform_local_pt(pos_w, pyaw, (-0.031, +0.115, z_sw))
        p_lift = transform_local_pt(pos_w, pyaw, (-0.031, +0.125, 0.145))

        def on_swipe(c, _k):
            c.custom_activity = 0.72
            c.custom_speed = 0.22

        wps = [
            FrankaWaypoint(
                "hover_card",
                lambda c: obj_pos(c, "card")
                + np.array([0, 0, 0.10]),
                rot_pick,
                0.036,
                ori_tol=0.07,
                max_steps=48,
            ),
            FrankaWaypoint("descend_card", lambda c: obj_pos(c, "card") + np.array([0, 0, 0.018 + gdz]), rot_pick, 0.036, tol=0.006, max_steps=38, speed=0.013),
            FrankaWaypoint(
                "grasp_card", lambda c: obj_pos(c, "card") + np.array([0, 0, 0.018 + gdz]), rot_pick, 0.000,
                dwell=18, max_steps=26, speed=0.008, on_enter=lambda c: c.emit(0.005, "grip_card"),
            ),
            # Lift straight up out of the 24mm acrylic CardHolder walls before translating horizontally to slot entry!
            FrankaWaypoint(
                "lift_from_holder",
                lambda c: np.array(
                    [
                        obj_pos(c, "card")[0],
                        obj_pos(c, "card")[1],
                        0.098,
                    ]
                ),
                rot_pick,
                0.000,
                tol=0.010,
                max_steps=28,
                speed=0.008,
                ori_weight=0.65,
            ),
            FrankaWaypoint(
                "lift_to_slot_entry",
                p_entry,
                rot_swipe,
                0.000,
                tol=0.010,
                ori_tol=0.07,
                max_steps=42,
                speed=0.008,
                ori_weight=0.65,
            ),
            FrankaWaypoint(
                "enter_pos_slot",
                p_in,
                rot_swipe,
                0.000,
                tol=0.010,
                max_steps=28,
                speed=0.008,
                ori_weight=0.65,
                on_enter=lambda c: c.emit(0.009, "slot_entry_tap"), on_step=on_swipe,
            ),
            FrankaWaypoint(
                "swipe_through_pos",
                p_out,
                rot_swipe,
                0.000,
                tol=0.014,
                dwell=4,
                max_steps=50,
                speed=0.012,
                ori_weight=0.65,
                on_step=on_swipe,
                on_exit=lambda c: c.emit(0.018, "pos_swipe_complete_click"),
            ),
            FrankaWaypoint(
                "exit_lift",
                p_lift,
                rot_swipe,
                0.000,
                dwell=12,
                max_steps=32,
                speed=0.015,
            ),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        pos_w, pyaw, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "card")
        loc_x, loc_y = rot2d_xy(-pyaw, p[0] - pos_w[0], p[1] - pos_w[1])
        ok = (loc_y > 0.065) and (abs(loc_x - (-0.031)) < 0.038)
        return ok, {"final_card_pos": p.round(4).tolist(), "reader_local_xy": [round(loc_x, 4), round(loc_y, 4)]}

    return BenchTaskDef(
        task_id="tac_06_credit_card_pos",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Smooth Credit Card Swipe through Narrow USB Magnetic Reader Slot",
        title_zh="薄 PVC 磁条卡平顺刷过桌面 USB 磁条读卡槽",
        duration_s=7.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="scrape",
            prompt="A slim PVC credit card swipes smoothly through a narrow magnetic card reader slot.",
            mass_kg=0.04,
            texture_cutoff_hz=13000.0,
        ),
        contact_pairs=[
            ("card_pos", ("CreditCard",), ("PosTerminal",)),
            ("card_holder", ("CreditCard",), ("CardHolder",)),
        ],
        camera_eye=(1.16, -0.36, 0.54),
        camera_lookat=(0.48, 0.0, 0.08),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 14. tac_07_bimanual_bottle_cap (ALOHA 2 + GelSight) — Nongfu Spring 550ml Bottle & Clean Red Cap
#     JD/Taobao SKU: 农夫山泉 550ml 天然水（随机瓶位 + 随机盲拧反转落扣角度）
# ---------------------------------------------------------------------------
def _make_bottle_cap_assets() -> tuple[str, str]:
    bt = MeshAsset("WaterBottle", mass_kg=0.28)
    bt.set_friction(1.15, 1.05, 0.01)
    m_pet = bt.mat("pet_clear", (0.86, 0.95, 1.0), roughness=0.04, opacity=0.30, clearcoat=1.0, ior=1.54)
    m_red = bt.mat("nongfu_red", (0.82, 0.10, 0.12), roughness=0.35, clearcoat=0.30)
    m_wht = bt.mat("nongfu_white", (0.96, 0.96, 0.97), roughness=0.38)

    bt_prof = [
        (0.0, 0.0), (0.026, 0.0), (0.030, 0.005), (0.030, 0.042),
        (0.0282, 0.047), (0.030, 0.052), (0.030, 0.095),
        (0.027, 0.112), (0.018, 0.124), (0.013, 0.128), (0.013, 0.145), (0.011, 0.145),
    ]
    bt.add_lathe("pet_bottle", bt_prof, m_pet, segments=64, double_sided=True)
    bt.add_lathe("label_red", [(0.0306, 0.044), (0.0306, 0.088)], m_red, segments=64)
    bt.add_lathe("label_white", [(0.0308, 0.055), (0.0308, 0.076)], m_wht, segments=64)
    bt.add_col_cylinder("col_body", (0.0, 0.0, 0.062), 0.030, 0.124)
    bt.add_col_cylinder("col_neck", (0.0, 0.0, 0.134), 0.013, 0.022)
    bottle_usd = bt.export("tac_07_water_bottle")

    # Authentic solid-red ribbed plastic cap (no fake top visual yaw bar -> thread alignment is purely tactile!)
    cp = MeshAsset("BottleCap", mass_kg=0.022)
    cp.set_friction(1.30, 1.15, 0.02)
    m_cap = cp.mat("nongfu_cap_red", (0.84, 0.10, 0.12), roughness=0.34, clearcoat=0.25)
    cp.add_lathe(
        "cap_shell",
        [(0.014, -0.009), (0.0182, -0.009), (0.0185, 0.008), (0.017, 0.010), (0.0, 0.010)],
        m_cap, segments=36,
    )
    cp.add_col_hollow_wedges("col_skirt", 0.0, 0.017, 0.017, 0.018, wall=0.0032, segments=14, closed_bottom=False)
    cp.add_col_cylinder("col_top", (0.0, 0.0, 0.008), 0.018, 0.004)
    cap_usd = cp.export("tac_07_bottle_cap")
    return bottle_usd, cap_usd


def task_tac_07_bimanual_bottle_cap() -> BenchTaskDef:
    bottle_usd, cap_usd = _make_bottle_cap_assets()
    def_bottle_pos = (0.44, 0.0, 0.002)

    def entities():
        return {
            "bottle": rigid_cfg("WaterBottle", bottle_usd, def_bottle_pos),
            "cap": rigid_cfg("BottleCap", cap_usd, (def_bottle_pos[0], def_bottle_pos[1], 0.152)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        bx = def_bottle_pos[0] + float(rng.uniform(-0.022, 0.022))
        by = def_bottle_pos[1] + float(rng.uniform(-0.022, 0.022))
        cap_yaw0 = float(rng.uniform(-math.pi, math.pi))
        rev_deg = float(rng.uniform(28.0, 62.0))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "bottle": pose7_from_xyzyaw(bx, by, 0.002, 0.0),
                "cap": pose7_from_xyzyaw(bx, by, 0.152, cap_yaw0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "bottle_xy": [round(bx, 5), round(by, 5)],
                "cap_init_yaw_deg": round(math.degrees(cap_yaw0), 2),
                "thread_drop_rev_deg": round(rev_deg, 2),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "bottle_xy" in spec.params:
            bx, by = float(spec.params["bottle_xy"][0]), float(spec.params["bottle_xy"][1])
            rev_deg = float(spec.params.get("thread_drop_rev_deg", 42.0))
        else:
            bx, by, rev_deg = def_bottle_pos[0], def_bottle_pos[1], 42.0
        return (bx, by), rev_deg

    def factory(ctx):
        bottle_xy, rev_deg = _spec_params(ctx)
        ctx.cap_yaw_start = None
        ctx.cap_max_delta_yaw = 0.0

        def track_yaw(c, _k):
            y = quat_yaw(obj_quat_xyzw(c, "cap"))
            if c.cap_yaw_start is None:
                c.cap_yaw_start = y
            dy = abs(math.atan2(math.sin(y - c.cap_yaw_start), math.cos(y - c.cap_yaw_start)))
            if dy > c.cap_max_delta_yaw:
                c.cap_max_delta_yaw = dy
            c.custom_activity = 0.55

        rl_hold = aloha_horizontal("left", yaw=0.0, device=ctx.device)
        rr0 = aloha_top_down("right", yaw=0.0, device=ctx.device)
        rr_rev = aloha_top_down("right", yaw=math.radians(-rev_deg), device=ctx.device)
        rr_tight1 = aloha_top_down("right", yaw=math.radians(28.0), device=ctx.device)
        rr_tight2 = aloha_top_down("right", yaw=math.radians(88.0), device=ctx.device)

        l_pre = (bottle_xy[0], bottle_xy[1] + 0.120, 0.068)
        # Center pads right across bottle diameter (r=30mm) so closing stabilizes squarely without forward ejection!
        l_grip = (bottle_xy[0], bottle_xy[1] + 0.004, 0.068)
        l_hold_g = 0.0265
        cap_g = 0.0145

        wps = [
            BimanualWaypoint("approach_bottle_and_cap", l_pre, rl_hold, 0.042, (bottle_xy[0], bottle_xy[1] - 0.06, 0.22), rr0, 0.036, max_steps=45),
            BimanualWaypoint(
                "align_grip", l_grip, rl_hold, 0.042,
                lambda c: obj_pos(c, "cap") + np.array([0, 0, 0.055]), rr0, 0.036,
                tol=0.012, max_steps=42, speed=0.012,
            ),
            BimanualWaypoint(
                "left_stabilize_right_descend", l_grip, rl_hold, l_hold_g,
                lambda c: obj_pos(c, "cap") + np.array([0, 0, 0.002]), rr0, 0.036,
                tol=0.010, dwell=6, max_steps=40, speed=0.010,
                on_enter=lambda c: c.emit(0.006, "hold_bottle"),
            ),
            BimanualWaypoint(
                "right_grasp_cap", l_grip, rl_hold, l_hold_g,
                lambda c: obj_pos(c, "cap") + np.array([0, 0, 0.002]), rr0, cap_g,
                dwell=12, max_steps=20, speed=0.007, on_step=track_yaw,
            ),
            BimanualWaypoint(
                "reverse_anti_cross_thread", l_grip, rl_hold, l_hold_g,
                lambda c: np.array([obj_pos(c, "bottle")[0], obj_pos(c, "bottle")[1], 0.1525]), rr_rev, cap_g,
                tol=0.014, ori_tol=0.14, dwell=4, max_steps=34, speed=0.008, ori_weight=0.55, symmetric_jaws=False,
                on_step=track_yaw, on_exit=lambda c: c.emit(0.012, "thread_drop_click"),
            ),
            BimanualWaypoint(
                "tighten_turn_1", l_grip, rl_hold, l_hold_g,
                lambda c: np.array([obj_pos(c, "bottle")[0], obj_pos(c, "bottle")[1], 0.1515]), rr_tight1, cap_g,
                tol=0.014, ori_tol=0.14, dwell=4, max_steps=38, speed=0.008, ori_weight=0.55, symmetric_jaws=False,
                on_step=track_yaw,
            ),
            BimanualWaypoint(
                "tighten_turn_2", l_grip, rl_hold, l_hold_g,
                lambda c: np.array([obj_pos(c, "bottle")[0], obj_pos(c, "bottle")[1], 0.1505]), rr_tight2, cap_g,
                tol=0.014, ori_tol=0.16, dwell=4, max_steps=42, speed=0.008, ori_weight=0.55, symmetric_jaws=False,
                on_step=track_yaw, on_exit=lambda c: c.emit(0.016, "cap_tight_stop"),
            ),
            # Release cap & lift right arm clear FIRST while left arm keeps stabilizing the bottle!
            BimanualWaypoint("release_cap", l_grip, rl_hold, l_hold_g, lambda c: np.array([obj_pos(c, "bottle")[0], obj_pos(c, "bottle")[1], 0.149]), rr_tight2, 0.036, dwell=10, max_steps=16, speed=0.007, symmetric_jaws=False),
            BimanualWaypoint("lift_right_clear", l_grip, rl_hold, l_hold_g, (bottle_xy[0], bottle_xy[1] - 0.04, 0.22), rr_tight2, 0.036, tol=0.016, max_steps=24, speed=0.014, symmetric_jaws=False),
            BimanualWaypoint("release_bottle", l_grip, rl_hold, 0.042, (bottle_xy[0], bottle_xy[1] - 0.06, 0.22), rr0, 0.036, dwell=8, max_steps=14, speed=0.008),
            BimanualWaypoint("retract", l_pre, rl_hold, 0.042, (bottle_xy[0], bottle_xy[1] - 0.08, 0.22), rr0, 0.036, dwell=12, max_steps=34, speed=0.014),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        _, rev_deg = _spec_params(ctx)
        pb = obj_pos(ctx, "bottle")
        pc = obj_pos(ctx, "cap")
        up_b = quat_up_z(obj_quat_xyzw(ctx, "bottle"))
        xy = float(np.hypot(pc[0] - pb[0], pc[1] - pb[1]))
        deg = math.degrees(ctx.cap_max_delta_yaw)
        ok = (up_b > 0.88) and (xy < 0.032) and (0.125 < pc[2] < 0.185) and (deg > 25.0)
        return ok, {
            "bottle_pos": pb.round(4).tolist(),
            "cap_pos": pc.round(4).tolist(),
            "bottle_up_z": round(up_b, 3),
            "cap_xy_err_m": round(xy, 4),
            "cap_rotation_deg": round(deg, 1),
            "thread_drop_rev_deg": round(rev_deg, 1),
        }

    return BenchTaskDef(
        task_id="tac_07_bimanual_bottle_cap",
        modality="tactile",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Nongfu Spring Water Bottle Anti-Cross-Thread Cap Twist",
        title_zh="双臂稳定矿泉水瓶并盲拧反转寻扣旋紧红瓶盖",
        duration_s=12.6,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="scrape",
            prompt="A plastic mineral water bottle cap clicks onto its thread in reverse and twists tightly shut while the opposite arm holds the bottle steady.",
            mass_kg=0.10,
        ),
        contact_pairs=[
            ("cap_bottle", ("BottleCap",), ("WaterBottle",)),
            ("bottle_table", ("WaterBottle",), ("Table",)),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, 0.0, 0.12),
        camera_fov=50.0,
    )


def get_tasks() -> list[BenchTaskDef]:
    return [
        task_tac_01_bimanual_cable_sliding(),
        task_tac_02_hdmi_insertion(),
        task_tac_03_paper_cup_lift(),
        task_tac_04_bimanual_cucumber_peel(),
        task_tac_05_pencil_sharpener(),
        task_tac_06_credit_card_pos(),
        task_tac_07_bimanual_bottle_cap(),
    ]
