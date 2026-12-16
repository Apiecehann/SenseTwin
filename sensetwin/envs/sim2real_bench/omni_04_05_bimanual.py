"""Bimanual Omni-Modal Tasks O04–O05 (ALOHA 2 + Curved Wedge XenseWS + Dorsal-Up Dual D435 + 3D + 48 kHz BOYA Audio):
- O04 (`omni_04_bimanual_stapler`): Bimanual cardstock throat feed to backstop & power-saving stapler metal clinch
- O05 (`omni_05_bimanual_slot_battery`): Bimanual sloped spring-bay cylindrical battery insertion & TEST buzzer check
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .d06_control import light_workcell, tcp
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import ASSET_OUT_DIR, MeshAsset, bind_pbr_material
from .omni_01_03_single import _sloped_deck_frame
from .randomization import (
    EpisodeSpec,
    pose7_from_pos_quat,
    pose7_from_xyzyaw,
    sample_arm_joint_noise,
)
from .servos import aloha_top_down, rot_euler
from .sim26_common import (
    add_vis_cylinder,
    hinge_child_pose,
    make_blue_scissor_jack_usd,
    quat_mul_xyzw,
    set_kinematic_pose,
    sim26_rigid_cfg,
)
from .task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    euler_quat,
    obj_pos,
    poise_ready_joints,
    quat_rotate_vec,
    yaw_quat,
)


# =============================================================================
# O04: omni_04_bimanual_stapler — Sloped Power-Saving Stapler Backstop Feed & Metal Clinch
# =============================================================================
def _cardstock_texture() -> Path:
    """Matte 250g/m^2 cream cardstock with printed 10+/-3 mm header staple target box (zero Chinese text)."""
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_OUT_DIR / "o04_target_cardstock.png"
    if path.is_file():
        return path
    w, h = 512, 360
    img = Image.new("RGB", (w, h), (236, 233, 224))
    dr = ImageDraw.Draw(img)
    # Border & printed header staple target box near -Y insertion edge
    dr.rectangle((18, 18, w - 18, h - 18), outline=(182, 178, 168), width=3)
    # Dashed/solid crimson target box at insertion margin
    dr.rectangle((42, 165, 118, 225), outline=(196, 58, 52), width=5)
    dr.line((150, 120, w - 48, 120), fill=(150, 154, 162), width=4)
    dr.line((150, 175, w - 48, 175), fill=(170, 174, 180), width=3)
    dr.line((150, 225, w - 96, 225), fill=(170, 174, 180), width=3)
    tmp = path.with_suffix(f".{os.getpid()}.png")
    img.save(tmp)
    os.replace(tmp, path)
    return path


_O04_CACHE: tuple[str, str, str, str, str, str] | None = None


def _make_o04_stapler_assets() -> tuple[str, str, str, str, str, str]:
    global _O04_CACHE
    if _O04_CACHE is not None:
        return _O04_CACHE

    # 1. Deli double-lever power-saving desktop stapler base (throat opens toward +Y for Left arm!)
    # Base runs along local Y: hinge rear at Y=-0.062, anvil & throat mouth at Y=+0.056, throat gap Z in [0.018, 0.028]
    sb = MeshAsset("EffortlessStaplerBase", kinematic=True)
    m_char = sb.mat("stapler_rubber_base", (0.14, 0.15, 0.17), roughness=0.72)
    m_body = sb.mat("stapler_ivory_abs", (0.86, 0.87, 0.88), roughness=0.46)
    m_steel = sb.mat("chrome_anvil", (0.76, 0.79, 0.83), roughness=0.25, metallic=0.90)

    sb.add_beveled_box("foot_pad", (0.0, 0.0, 0.005), (0.044, 0.136, 0.010), m_char, bevel=0.0018)
    sb.add_beveled_box("lower_frame", (0.0, -0.004, 0.013), (0.038, 0.126, 0.009), m_body, bevel=0.0014)
    # Brushed steel clinching anvil at Y=+0.046, Z_top = 0.0185
    sb.add_beveled_box("clinch_anvil", (0.0, +0.044, 0.0180), (0.024, 0.026, 0.0020), m_steel, bevel=0.0004)
    # Throat metal backstop at Y=+0.032 (stops card at exact 12 mm staple header margin!)
    sb.add_beveled_box("throat_backstop", (0.0, +0.028, 0.0235), (0.034, 0.006, 0.012), m_steel, bevel=0.0008)
    # Rear hinge towers at Y=-0.054
    sb.add_beveled_box("rear_pillar", (0.0, -0.052, 0.030), (0.038, 0.026, 0.034), m_body, bevel=0.0016)
    sb.add_col_box("col_base", (0.0, 0.0, 0.009), (0.044, 0.136, 0.018))
    sb.add_col_box("col_rear", (0.0, -0.052, 0.030), (0.038, 0.026, 0.034))
    sb.add_col_box("col_backstop", (0.0, +0.028, 0.0235), (0.034, 0.006, 0.012))
    base_usd = sb.export("o04_stapler_base")

    # 2. Hinged upper magazine & double-lever presser head (pivoted at rear hinge Y=-0.052, Z=0.038 about local X axis!)
    sh = MeshAsset("EffortlessStaplerHead", kinematic=True)
    m_head = sh.mat("stapler_head_abs", (0.88, 0.89, 0.90), roughness=0.44)
    m_cap = sh.mat("stapler_slate_cap", (0.20, 0.36, 0.54), roughness=0.48)
    m_rail = sh.mat("magazine_steel", (0.72, 0.75, 0.79), roughness=0.28, metallic=0.88)
    # Local origin at rear hinge (0, 0, 0); magazine extends +Y to +0.112 m!
    sh.add_beveled_box("steel_magazine", (0.0, +0.055, -0.005), (0.026, 0.106, 0.012), m_rail, bevel=0.0010)
    sh.add_beveled_box("upper_lever", (0.0, +0.054, +0.008), (0.036, 0.114, 0.016), m_head, bevel=0.0020)
    sh.add_beveled_box("presser_pad", (0.0, +0.082, +0.017), (0.038, 0.054, 0.006), m_cap, bevel=0.0015)
    sh.add_col_box("col_head", (0.0, +0.010, 0.0), (0.020, 0.020, 0.010))
    head_usd = sh.export("o04_stapler_head_v2")

    # 3. 250g/m^2 double-ply rigid matte cardstock with printed target box + X-thick trailing grip spine on +Y edge
    cd = MeshAsset("TargetCardstock", kinematic=True)
    m_card = bind_pbr_material(cd.stage, f"{cd.mat_root}/Card", (0.90, 0.89, 0.85), texture_file=_cardstock_texture(), roughness=0.82)
    m_tab = cd.mat("card_grip_spine", (0.84, 0.82, 0.77), roughness=0.78)
    # Card sheet: 72 mm along X x 96 mm along Y (Y in [-0.048, +0.048]) x 2.6 mm thick
    cd.add_beveled_box("card_sheet", (0.0, 0.0, 0.0), (0.072, 0.096, 0.0026), m_card, bevel=0.0004)
    # Folded trailing grip spine at Y=+0.035 (10 mm along X x 26 mm along Y x 18 mm tall -> pinched along +/-X by outward-camera Left XenseWS!)
    cd.add_beveled_box("grip_fold", (0.0, +0.035, +0.010), (0.010, 0.026, 0.018), m_tab, bevel=0.0010)
    # Non-interfering internal rigid-body collider at leading margin (-0.028 Y) so closed XenseWS never gets infinite-mass self-push!
    cd.add_col_box("col_card_hub", (0.0, -0.028, 0.0), (0.003, 0.003, 0.001))
    card_usd = cd.export("o04_target_cardstock_v3")

    # 4. Clinched 12# silver metallic staple crown (spawned hidden inside stapler magazine, locked onto card target box on clinch!)
    sp = MeshAsset("StapledCrownPin", kinematic=True)
    m_pin = sp.mat("bright_staple_wire", (0.86, 0.88, 0.92), roughness=0.18, metallic=0.95)
    sp.add_beveled_box("crown_wire", (0.0, 0.0, 0.0022), (0.0125, 0.0016, 0.0016), m_pin, bevel=0.0003)
    sp.add_col_box("col_crown", (0.0, 0.0, 0.0022), (0.012, 0.0016, 0.0016))
    pin_usd = sp.export("o04_staple_pin_v2")

    # 5. Desktop input card stand & finished output tray on Left (+Y) side
    st = MeshAsset("CardstockStand", kinematic=True)
    m_st = st.mat("stand_slate", (0.17, 0.18, 0.20), roughness=0.68)
    st.add_beveled_box("base", (0.0, 0.0, 0.004), (0.088, 0.108, 0.008), m_st, bevel=0.0014)
    st.add_beveled_box("pedestal", (0.0, 0.0, 0.022), (0.076, 0.086, 0.028), m_st, bevel=0.0014)
    st.add_col_box("col_ped", (0.0, 0.0, 0.018), (0.084, 0.100, 0.036))
    stand_usd = st.export("o04_card_stand")

    tr = MeshAsset("FinishedCardTray", kinematic=True)
    m_tr = tr.mat("tray_charcoal", (0.20, 0.23, 0.27), roughness=0.64)
    tr.add_beveled_box("floor", (0.0, 0.0, 0.003), (0.098, 0.118, 0.006), m_tr, bevel=0.0012)
    for sx, tag in ((-0.047, "f"), (+0.047, "b")):
        tr.add_beveled_box(f"rim_{tag}", (sx, 0.0, 0.008), (0.004, 0.118, 0.008), m_tr, bevel=0.0008)
    tr.add_col_box("col_tray", (0.0, 0.0, 0.003), (0.098, 0.118, 0.006))
    tray_usd = tr.export("o04_finished_tray")

    _O04_CACHE = (base_usd, head_usd, card_usd, pin_usd, stand_usd, tray_usd)
    return _O04_CACHE


def task_omni_04_bimanual_stapler() -> BenchTaskDef:
    VARIANTS = ((66.0, 4.0), (80.0, 7.0), (94.0, 10.0))
    def_jack = (0.435, -0.030, 0.0)
    def_stand = (0.420, +0.180, 0.0)
    def_tray = (0.330, +0.190, 0.0)
    CARD_STAND_Z = 0.038
    HEAD_OPEN_RAD = math.radians(15.0)

    def _head_pose(deck_w: np.ndarray, q_deck: tuple[float, float, float, float], head_rad: float):
        piv = deck_w + quat_rotate_vec(np.asarray(q_deck), (0.0, -0.052, 0.038))
        # Positive rx lifts +Y front of stapler head UP!
        return hinge_child_pose(piv, q_deck, "x", +head_rad)

    def entities_variant(variant_id: int = 1):
        h_mm, t_deg = VARIANTS[int(variant_id) % len(VARIANTS)]
        jack_usd = make_blue_scissor_jack_usd(h_mm, t_deg)
        base_usd, head_usd, card_usd, pin_usd, stand_usd, tray_usd = _make_o04_stapler_assets()
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((def_jack[0], def_jack[1]), h_mm, t_deg, 0.0)
        hp, hq = _head_pose(deck_w, q_deck, HEAD_OPEN_RAD)
        pin_hide = deck_w + quat_rotate_vec(np.asarray(q_deck), (0.0, +0.038, 0.034))
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id="omni_04_bimanual_stapler", slot="jack", kinematic=True),
            "stapler_base": sim26_rigid_cfg("EffortlessStaplerBase", base_usd, tuple(float(v) for v in deck_w), rot=q_deck, task_id="omni_04_bimanual_stapler", slot="stapler_base", anchor="center", kinematic=True),
            "stapler_head": sim26_rigid_cfg("EffortlessStaplerHead", head_usd, tuple(float(v) for v in hp), rot=hq, anchor="center", kinematic=True),
            "card_stand": sim26_rigid_cfg("CardstockStand", stand_usd, def_stand, kinematic=True),
            "output_tray": sim26_rigid_cfg("FinishedCardTray", tray_usd, def_tray, kinematic=True),
            "card": sim26_rigid_cfg("TargetCardstock", card_usd, (def_stand[0], def_stand[1], CARD_STAND_Z), task_id="omni_04_bimanual_stapler", slot="card", anchor="center", kinematic=True),
            "staple_pin": sim26_rigid_cfg("StapledCrownPin", pin_usd, tuple(float(v) for v in pin_hide), rot=q_deck, anchor="center", kinematic=True),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, t_deg = VARIANTS[vid]
        jx = def_jack[0] + float(rng.uniform(-0.012, 0.012))
        jy = def_jack[1] + float(rng.uniform(-0.012, 0.012))
        jyaw = math.radians(float(rng.uniform(-10.0, 10.0)))
        sx = def_stand[0] + float(rng.uniform(-0.010, 0.010))
        sy = def_stand[1] + float(rng.uniform(-0.010, 0.010))
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        hp, hq = _head_pose(deck_w, q_deck, HEAD_OPEN_RAD)
        pin_hide = deck_w + quat_rotate_vec(np.asarray(q_deck), (0.0, +0.038, 0.034))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "stapler_base": pose7_from_pos_quat(deck_w, q_deck),
                "stapler_head": pose7_from_pos_quat(hp, hq),
                "card_stand": pose7_from_xyzyaw(sx, sy, 0.0, 0.0),
                "output_tray": pose7_from_xyzyaw(def_tray[0], def_tray[1], 0.0, 0.0),
                "card": pose7_from_xyzyaw(sx, sy, CARD_STAND_Z, 0.0),
                "staple_pin": pose7_from_pos_quat(pin_hide, q_deck),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.012),
            params={
                "jack_h_mm": h_mm,
                "tilt_deg": t_deg,
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw_deg": round(math.degrees(jyaw), 2),
                "stand_xy": [round(sx, 5), round(sy, 5)],
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            h_mm, t_deg = float(p["jack_h_mm"]), float(p["tilt_deg"])
            jx, jy = float(p["jack_xy"][0]), float(p["jack_xy"][1])
            jyaw = math.radians(float(p["jack_yaw_deg"]))
            sx, sy = float(p["stand_xy"][0]), float(p["stand_xy"][1])
        else:
            h_mm, t_deg = VARIANTS[1]
            jx, jy, jyaw = def_jack[0], def_jack[1], 0.0
            sx, sy = def_stand[0], def_stand[1]
        deck_w, q_deck, n_w, x_w, y_w = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        return deck_w, q_deck, n_w, x_w, y_w, math.radians(t_deg), jyaw, (sx, sy)

    def factory(ctx):
        # Elevated outward-camera Dorsal-Up ready posture (`yaw=pi`, Z_start ~ 0.17 m -> 0 ready_robot_prop_contacts & 0 inter-arm contact!)
        poise_ready_joints(ctx, [
            ("robot_left", ctx.servo.left, (-0.53020, -0.220, 0.560, 0.0, 1.240, -2.10099), 0.036),
            ("robot_right", ctx.servo.right, (0.58261, -0.220, 0.560, 0.0, 1.240, 2.15341), 0.036),
        ])
        deck_w, q_deck, n_w, x_w, y_w, t_rad, jyaw, s_xy = _spec(ctx)

        audited = bool(getattr(ctx, "collection_v2", False))
        if audited:
            from .collection_mechanisms import Cycle
            ctx.cycle = Cycle()
        ctx.head_rad = HEAD_OPEN_RAD
        ctx.card_carried = False
        ctx.card_placed = False
        ctx.backstop_seated = False
        ctx.staple_clinched = False
        ctx.head_rebounded = False
        ctx.card_pose_p = np.array([s_xy[0], s_xy[1], CARD_STAND_Z], dtype=np.float64)
        ctx.card_pose_q = (0.0, 0.0, 0.0, 1.0)

        # Grip offset: Left arm grips the card's +Y trailing grip spine `(0, +0.035, +0.011)`
        grip_local = (0.0, +0.035, +0.011)

        def _sync_props(c):
            set_kinematic_pose(c, "card", c.card_pose_p, c.card_pose_q)
            hp, hq = _head_pose(deck_w, q_deck, c.head_rad)
            set_kinematic_pose(c, "stapler_head", hp, hq)
            if c.staple_clinched:
                # Clinched 12# silver staple rides permanently inside the card's header target box (-0.037 m Y)!
                pin_p = c.card_pose_p + quat_rotate_vec(np.asarray(c.card_pose_q), (0.0, -0.037, 0.0018))
                set_kinematic_pose(c, "staple_pin", pin_p, c.card_pose_q)

        def on_post(c):
            lt = tcp(c.servo.left)
            rt = tcp(c.servo.right)
            is_scripted = bool(getattr(c, "scripted", True))
            if is_scripted and not audited:
                if c.phase == "grasp_card":
                    c.card_carried = True
                if c.card_carried and not c.card_placed:
                    q_use = q_deck if c.phase in ("align_throat_3d", "feed_to_backstop", "press_stapler_clinch", "release_stapler_head", "withdraw_stapled_card") else (0.0, 0.0, 0.0, 1.0)
                    c.card_pose_q = q_use
                    c.card_pose_p = lt - quat_rotate_vec(np.asarray(q_use), grip_local)

                if c.phase in ("feed_to_backstop", "press_stapler_clinch"):
                    rel_c = float(np.dot(c.card_pose_p - deck_w, y_w))
                    if rel_c <= 0.095 and not c.backstop_seated:
                        c.backstop_seated = True
                        c.emit(0.008, "card_seated_on_throat_backstop")

                if c.phase == "press_stapler_clinch":
                    hz_r = float(np.dot(rt - deck_w, n_w))
                    prog = float(np.clip((0.088 - hz_r) / 0.022, 0.0, 1.0))
                    c.head_rad = HEAD_OPEN_RAD * (1.0 - prog)
                    if prog >= 0.78 and c.backstop_seated and not c.staple_clinched:
                        c.staple_clinched = True
                        c.head_rad = math.radians(1.0)
                        c.emit(0.042, "deli_stapler_metal_pierce_clinch")
                elif c.phase in ("release_stapler_head", "withdraw_stapled_card", "place_finished_tray", "release_tray", "retract_both"):
                    c.head_rad = min(HEAD_OPEN_RAD, c.head_rad + 0.045)
                    if c.head_rad >= HEAD_OPEN_RAD * 0.85:
                        c.head_rebounded = True

                if c.phase == "release_tray":
                    c.card_placed = True
                    c.card_pose_p = np.array([def_tray[0], def_tray[1], 0.0085], dtype=np.float64)
                    c.card_pose_q = (0.0, 0.0, 0.0, 1.0)
            else:
                was_backstop_seated_prev = bool(c.backstop_seated)
                lg_w = float(c.servo.left.robot.data.joint_pos.torch[0, c.servo.left.finger_ids[0]].item())
                pick_anchor = c.card_pose_p + quat_rotate_vec(np.asarray(c.card_pose_q), grip_local)
                if not c.card_carried and not c.card_placed and lg_w < 0.016 and float(np.linalg.norm(lt - pick_anchor)) < 0.036:
                    c.card_carried = True
                if c.card_carried and not c.card_placed:
                    if lg_w >= 0.018:
                        if (
                            c.staple_clinched
                            and c.head_rebounded
                            and math.hypot(float(c.card_pose_p[0]) - def_tray[0], float(c.card_pose_p[1]) - def_tray[1]) < 0.045
                            and float(c.card_pose_p[2]) < 0.040
                        ):
                            c.card_placed = True
                            c.card_carried = False
                            c.card_pose_p = np.array([def_tray[0], def_tray[1], 0.0085], dtype=np.float64)
                            c.card_pose_q = (0.0, 0.0, 0.0, 1.0)
                        else:
                            # Premature left-gripper release drops the card onto the table surface!
                            c.card_carried = False
                            c.card_pose_p = np.array([float(c.card_pose_p[0]), float(c.card_pose_p[1]), 0.002], dtype=np.float64)
                            c.card_pose_q = (0.0, 0.0, 0.0, 1.0)
                    else:
                        q_use = q_deck if float(np.linalg.norm(lt - deck_w)) < 0.22 else (0.0, 0.0, 0.0, 1.0)
                        c.card_pose_q = q_use
                        c.card_pose_p = lt - quat_rotate_vec(np.asarray(q_use), grip_local)
                        lx_c = float(np.dot(c.card_pose_p - deck_w, x_w))
                        ly_c = float(np.dot(c.card_pose_p - deck_w, y_w))
                        lz_c = float(np.dot(c.card_pose_p - deck_w, n_w))
                        # Modeled stapler throat gap is Z in [0.018, 0.028] m, anvil/backstop width +/-16 mm
                        in_throat = abs(lx_c) <= 0.016 and 0.070 <= ly_c <= 0.095 and 0.018 <= lz_c <= 0.028
                        if not c.staple_clinched:
                            if in_throat:
                                if not c.backstop_seated:
                                    c.backstop_seated = True
                                    if not getattr(c, "_emitted_backstop", False):
                                        c._emitted_backstop = True
                                        c.emit(0.008, "card_seated_on_throat_backstop")
                            else:
                                c.backstop_seated = False
                if not c.card_carried and not c.staple_clinched:
                    c.backstop_seated = False

                rx_d = float(np.dot(rt - deck_w, x_w))
                ry_d = float(np.dot(rt - deck_w, y_w))
                hz_r = float(np.dot(rt - deck_w, n_w))
                lx_c_now = float(np.dot(c.card_pose_p - deck_w, x_w))
                ly_c_now = float(np.dot(c.card_pose_p - deck_w, y_w))
                lz_c_now = float(np.dot(c.card_pose_p - deck_w, n_w))
                card_aligned_now = (
                    c.card_carried
                    and abs(lx_c_now) <= 0.016
                    and 0.070 <= ly_c_now <= 0.095
                    and 0.018 <= lz_c_now <= 0.028
                )
                if abs(rx_d) < 0.038 and -0.040 <= ry_d <= 0.050 and hz_r < 0.088:
                    prog = float(np.clip((0.088 - hz_r) / 0.022, 0.0, 1.0))
                    c.head_rad = HEAD_OPEN_RAD * (1.0 - prog)
                    if prog >= 0.78 and card_aligned_now and was_backstop_seated_prev and c.backstop_seated and not c.staple_clinched:
                        c.staple_clinched = True
                        c.head_rad = math.radians(1.0)
                        c.emit(0.042, "deli_stapler_metal_pierce_clinch")
                elif c.staple_clinched and hz_r >= 0.092:
                    c.head_rad = min(HEAD_OPEN_RAD, c.head_rad + 0.045)
                    if c.head_rad >= HEAD_OPEN_RAD * 0.85:
                        c.head_rebounded = True

            if audited:
                in_tray = (np.linalg.norm(c.card_pose_p[:2] - def_tray[:2]) < .045 and c.card_pose_p[2] < .040)
                c.cycle.staple((lx_c_now, ly_c_now, lz_c_now), c.head_rad, c.card_carried, in_tray)
            _sync_props(c)

        ctx.on_post_physics = on_post

        # Outward-facing Dorsal-Up wrist cameras (`yaw=pi`, jaws along +/-X -> zero wrist lockup & >65 mm inter-arm clearance!)
        rl_flat = aloha_top_down("left", yaw=math.pi, device=ctx.device)
        rl_slope = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(0.0, t_rad, 0.0, device=ctx.device) @ rl_flat
        rr_idle = aloha_top_down("right", yaw=math.pi, device=ctx.device)
        rr_press = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(0.0, t_rad, 0.0, device=ctx.device) @ rr_idle

        def dpt(lx: float, ly: float, lz: float) -> np.ndarray:
            return deck_w + lx * x_w + ly * y_w + lz * n_w

        # When card leading edge (-0.048 Y) touches backstop (+0.031 Y), card center is at ly = +0.079 -> grip spine TCP at ly = +0.114, lz = +0.033!
        r_home = np.array([0.400, -0.195, 0.175], dtype=np.float64)
        l_pick = np.array([s_xy[0], s_xy[1] + 0.035, CARD_STAND_Z + 0.011], dtype=np.float64)
        l_tray = np.array([def_tray[0], def_tray[1] + 0.035, 0.024], dtype=np.float64)

        g_open = 0.032
        g_card = 0.0055
        g_press = 0.0040

        wps = [
            BimanualWaypoint("hover_card", l_pick + (0, 0, 0.085), rl_flat, g_open, r_home, rr_idle, g_open, tol=0.010, max_steps=40, speed=0.013, symmetric_jaws=False),
            BimanualWaypoint("descend_card", l_pick, rl_flat, g_open, r_home, rr_idle, g_open, tol=0.005, max_steps=36, speed=0.009, symmetric_jaws=False),
            BimanualWaypoint("grasp_card", l_pick, rl_flat, g_card, r_home, rr_idle, g_press, dwell=14, max_steps=22, speed=0.007, symmetric_jaws=False),
            BimanualWaypoint("lift_card", l_pick + (0, 0, 0.080), rl_flat, g_card, dpt(0.0, +0.010, 0.115), rr_press, g_press, tol=0.010, max_steps=38, speed=0.012, symmetric_jaws=False),
            BimanualWaypoint("align_throat_3d", dpt(0.0, +0.158, 0.034), rl_slope, g_card, dpt(0.0, +0.006, 0.095), rr_press, g_press, tol=0.006, ori_tol=0.08, max_steps=50, speed=0.010, symmetric_jaws=False),
            BimanualWaypoint("feed_to_backstop", dpt(0.0, +0.110, 0.033), rl_slope, g_card, dpt(0.0, +0.006, 0.088), rr_press, g_press, tol=0.004, dwell=10, max_steps=56, speed=0.0065, symmetric_jaws=False),
            # Right arm presses stapler head down until metallic 12# clinch snap fires!
            BimanualWaypoint("press_stapler_clinch", dpt(0.0, +0.110, 0.033), rl_slope, g_card, dpt(0.0, +0.006, 0.058), rr_press, g_press, tol=0.004, dwell=14, max_steps=58, speed=0.0055, symmetric_jaws=False),
            # Right arm unloads FIRST so stapler head rebounds before Left withdraws card!
            BimanualWaypoint("release_stapler_head", dpt(0.0, +0.110, 0.033), rl_slope, g_card, dpt(0.0, -0.025, 0.118), rr_press, g_press, tol=0.008, dwell=8, max_steps=32, speed=0.012, symmetric_jaws=False),
            BimanualWaypoint("withdraw_stapled_card", dpt(0.0, +0.175, 0.058), rl_slope, g_card, r_home, rr_idle, g_open, tol=0.010, max_steps=34, speed=0.011, symmetric_jaws=False),
            BimanualWaypoint("place_finished_tray", l_tray, rl_flat, g_card, r_home, rr_idle, g_open, tol=0.008, max_steps=42, speed=0.011, symmetric_jaws=False),
            BimanualWaypoint("release_tray", l_tray, rl_flat, g_open, r_home, rr_idle, g_open, dwell=10, max_steps=18, speed=0.008, symmetric_jaws=False),
            BimanualWaypoint("retract_both", l_tray + (0, 0, 0.095), rl_flat, g_open, r_home, rr_idle, g_open, tol=0.012, dwell=18, max_steps=32, speed=0.013, symmetric_jaws=False),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        cp = obj_pos(ctx, "card")
        tray_err = float(np.hypot(cp[0] - def_tray[0], cp[1] - def_tray[1]))
        ok = (
            bool(ctx.backstop_seated)
            and bool(ctx.staple_clinched)
            and bool(ctx.head_rebounded)
            and bool(ctx.card_placed)
            and (tray_err < 0.045)
        )
        return bool(ok), {
            "backstop_seated": bool(ctx.backstop_seated),
            "staple_clinched": bool(ctx.staple_clinched),
            "head_rebounded": bool(ctx.head_rebounded),
            "finished_tray_err_mm": round(tray_err * 1000.0, 2),
        }

    return BenchTaskDef(
        task_id="omni_04_bimanual_stapler",
        modality="omni",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Sloped Stapler Throat-Backstop Card Feed & Metallic Clinch Audio",
        title_zh="双臂送硬卡纸入斜台订书机抵紧底挡并压穿听声装订",
        duration_s=16.5,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        post_scene_hook=light_workcell,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            prompt="One robotic hand slides stiff cardstock into a desktop stapler against the metal backstop while the second arm presses the lever down with a crisp metallic staple punch.",
            mass_kg=0.260,
        ),
        contact_pairs=[("head_card", ("EffortlessStaplerHead",), ("TargetCardstock",))],
        camera_eye=(0.88, -0.14, 0.50),
        camera_lookat=(0.43, +0.03, 0.11),
        camera_fov=48.0,
    )


# =============================================================================
# O05: omni_05_bimanual_slot_battery — Sloped Spring Battery Bay & TEST Buzzer Check
# =============================================================================
_O05_CACHE: tuple[str, str, str, str, str] | None = None


def _make_o05_battery_assets() -> tuple[str, str, str, str, str]:
    global _O05_CACHE
    if _O05_CACHE is not None:
        return _O05_CACHE

    # 1. Sloped open single-cell 18650 battery tester unit with Left bracing ear (+Y) and Right 20x20 TEST key (-Y)
    bt = MeshAsset("BatteryTesterUnit", kinematic=True)
    m_case = bt.mat("tester_charcoal_abs", (0.18, 0.20, 0.23), roughness=0.58)
    m_bay = bt.mat("bay_dark_nylon", (0.10, 0.11, 0.13), roughness=0.68)
    m_brass = bt.mat("pos_brass_clip", (0.84, 0.67, 0.26), roughness=0.28, metallic=0.90)
    m_ear = bt.mat("left_grip_ear", (0.25, 0.34, 0.44), roughness=0.62)
    m_led = bt.mat("status_led_bezel", (0.22, 0.68, 0.38), roughness=0.36)

    # Main tester deck (82 mm along X x 186 mm along Y x 18 mm base -> wide 126 mm Left-to-Right separation!)
    bt.add_beveled_box("chassis", (0.0, +0.008, 0.009), (0.082, 0.186, 0.018), m_case, bevel=0.0020)
    bt.add_col_box("col_chassis", (0.0, +0.008, 0.009), (0.082, 0.186, 0.018))
    # Left stabilizing grip ear at Y = +0.088 (20 mm wide along X, 20 mm tall above chassis)
    bt.add_beveled_box("brace_ear", (0.0, +0.088, 0.027), (0.020, 0.020, 0.020), m_ear, bevel=0.0018)

    # Open 18650 cylindrical battery cradle walls centered at Y = -0.022 (spans Y in [-0.060, +0.016], length 76 mm!)
    for sx, tag in ((-0.0135, "f"), (+0.0135, "b")):
        bt.add_beveled_box(f"bay_wall_{tag}", (sx, -0.022, 0.024), (0.005, 0.076, 0.014), m_bay, bevel=0.0008)
        bt.add_col_box(f"col_bay_{tag}", (sx, -0.022, 0.020), (0.004, 0.076, 0.006))
    bt.add_beveled_box("bay_end_pos", (0.0, -0.059, 0.025), (0.028, 0.005, 0.016), m_bay, bevel=0.0008)
    bt.add_beveled_box("bay_end_neg", (0.0, +0.015, 0.025), (0.028, 0.005, 0.016), m_bay, bevel=0.0008)
    # Positive brass U-contact terminal at Y = -0.0555
    bt.add_beveled_box("pos_terminal", (0.0, -0.0555, 0.026), (0.012, 0.0025, 0.014), m_brass, bevel=0.0004)
    # Buzzer grille & LED indicator next to TEST button on -Y side (TEST button at Y = -0.074)
    add_vis_cylinder(bt, "buzzer_can", (+0.024, -0.072, 0.021), 0.0075, 0.006, m_bay, bevel=0.0008)
    add_vis_cylinder(bt, "power_led", (-0.024, -0.072, 0.020), 0.0042, 0.004, m_led, bevel=0.0008)
    tester_usd = bt.export("o05_battery_tester_unit_v4")

    # 2. Articulated silver conical helical negative spring (at Y_local = +0.028, compresses +Y during insertion!)
    sp = MeshAsset("HelicalNegSpring", kinematic=True)
    m_spr = sp.mat("spring_chrome", (0.80, 0.83, 0.87), roughness=0.22, metallic=0.92)
    for k, (dy, rad) in enumerate(((-0.0045, 0.0042), (-0.0022, 0.0054), (0.0, 0.0065), (+0.0022, 0.0074))):
        add_vis_cylinder(sp, f"coil_{k}", (0.0, dy, 0.0), rad, 0.0014, m_spr, euler_deg=(90.0, 0.0, 0.0))
    sp.add_col_box("col_spring", (0.0, +0.003, 0.0), (0.004, 0.003, 0.004))
    spring_usd = sp.export("o05_helical_spring_v3")

    # 3. 20x20 mm large-cap red/orange TEST micro-switch push-button (at Y_local = -0.074)
    kb = MeshAsset("TestPushButton", kinematic=True)
    m_btn = kb.mat("test_cap_orange_red", (0.86, 0.24, 0.16), roughness=0.44)
    kb.add_beveled_box("keycap", (0.0, 0.0, 0.0), (0.020, 0.020, 0.008), m_btn, bevel=0.0014)
    kb.add_col_box("col_keycap", (0.0, 0.0, -0.003), (0.010, 0.010, 0.003))
    btn_usd = kb.export("o05_test_push_button_v2")

    # 4. Matte cylindrical 18650 test battery (Ø18.6 x 65 mm along local Y; crimson + band at -Y, silver - band at +Y!)
    cl = MeshAsset("MatteCylinderBattery", kinematic=True)
    m_wrap = cl.mat("matte_navy_wrap", (0.14, 0.26, 0.44), roughness=0.62)
    m_pos_ring = cl.mat("crimson_pos_ring", (0.82, 0.18, 0.18), roughness=0.52)
    m_neg_ring = cl.mat("silver_neg_cap", (0.76, 0.79, 0.83), roughness=0.26, metallic=0.88)
    add_vis_cylinder(cl, "cell_body", (0.0, 0.0, 0.0), 0.0093, 0.063, m_wrap, bevel=0.0010, euler_deg=(90.0, 0.0, 0.0))
    add_vis_cylinder(cl, "pos_band", (0.0, -0.024, 0.0), 0.00945, 0.009, m_pos_ring, euler_deg=(90.0, 0.0, 0.0))
    add_vis_cylinder(cl, "pos_nipple", (0.0, -0.0325, 0.0), 0.0042, 0.0025, m_brass, bevel=0.0005, euler_deg=(90.0, 0.0, 0.0))
    add_vis_cylinder(cl, "neg_cap", (0.0, +0.0315, 0.0), 0.0088, 0.0016, m_neg_ring, euler_deg=(90.0, 0.0, 0.0))
    # Non-interfering internal collider at positive nipple (-0.028 Y) so closed XenseWS never gets infinite-mass self-push!
    cl.add_col_box("col_cell_hub", (0.0, -0.028, 0.0), (0.002, 0.002, 0.002))
    cell_usd = cl.export("o05_matte_18650_battery_v2")

    # 5. Desktop V-groove battery staging dock on Right (-Y) side
    vb = MeshAsset("BatteryVBlock", kinematic=True)
    m_vb = vb.mat("vblock_slate", (0.16, 0.17, 0.19), roughness=0.68)
    vb.add_beveled_box("pedestal", (0.0, 0.0, 0.011), (0.052, 0.074, 0.022), m_vb, bevel=0.0015)
    for sx, ang in ((-0.012, -25.0), (+0.012, +25.0)):
        vb.add_beveled_box(f"cheek_{'a' if sx<0 else 'b'}", (sx, 0.0, 0.024), (0.014, 0.066, 0.006), m_vb, bevel=0.0008, euler_deg=(0.0, ang, 0.0))
    vb.add_col_box("col_vblock", (0.0, 0.0, 0.011), (0.052, 0.074, 0.022))
    vblock_usd = vb.export("o05_battery_vblock")

    _O05_CACHE = (tester_usd, spring_usd, btn_usd, cell_usd, vblock_usd)
    return _O05_CACHE


def task_omni_05_bimanual_slot_battery() -> BenchTaskDef:
    VARIANTS = ((66.0, 4.0), (80.0, 7.0), (94.0, 10.0))
    def_jack = (0.420, -0.005, 0.0)
    def_vblock = (0.385, -0.185, 0.0)
    CELL_DOCK_Z = 0.032

    def _sub_poses(deck_w: np.ndarray, q_deck: tuple[float, float, float, float], spring_comp_m: float, btn_dep_m: float):
        qd_arr = np.asarray(q_deck)
        sp_p = deck_w + quat_rotate_vec(qd_arr, (0.0, +0.009 + spring_comp_m, 0.0265))
        bt_p = deck_w + quat_rotate_vec(qd_arr, (0.0, -0.074, 0.0225 - btn_dep_m))
        return sp_p, bt_p

    def entities_variant(variant_id: int = 1):
        h_mm, t_deg = VARIANTS[int(variant_id) % len(VARIANTS)]
        jack_usd = make_blue_scissor_jack_usd(h_mm, t_deg)
        tester_usd, spring_usd, btn_usd, cell_usd, vblock_usd = _make_o05_battery_assets()
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((def_jack[0], def_jack[1]), h_mm, t_deg, 0.0)
        sp_p, bt_p = _sub_poses(deck_w, q_deck, 0.0, 0.0)
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id="omni_05_bimanual_slot_battery", slot="jack", kinematic=True),
            "tester": sim26_rigid_cfg("BatteryTesterUnit", tester_usd, tuple(float(v) for v in deck_w), rot=q_deck, task_id="omni_05_bimanual_slot_battery", slot="tester", anchor="center", kinematic=True),
            "neg_spring": sim26_rigid_cfg("HelicalNegSpring", spring_usd, tuple(float(v) for v in sp_p), rot=q_deck, anchor="center", kinematic=True),
            "test_btn": sim26_rigid_cfg("TestPushButton", btn_usd, tuple(float(v) for v in bt_p), rot=q_deck, anchor="center", kinematic=True),
            "vblock": sim26_rigid_cfg("BatteryVBlock", vblock_usd, def_vblock, kinematic=True),
            "battery": sim26_rigid_cfg("MatteCylinderBattery", cell_usd, (def_vblock[0], def_vblock[1], CELL_DOCK_Z), task_id="omni_05_bimanual_slot_battery", slot="battery", anchor="center", kinematic=True),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, t_deg = VARIANTS[vid]
        jx = def_jack[0] + float(rng.uniform(-0.012, 0.012))
        jy = def_jack[1] + float(rng.uniform(-0.012, 0.012))
        jyaw = math.radians(float(rng.uniform(-10.0, 10.0)))
        vx = def_vblock[0] + float(rng.uniform(-0.010, 0.010))
        vy = def_vblock[1] + float(rng.uniform(-0.010, 0.010))
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        sp_p, bt_p = _sub_poses(deck_w, q_deck, 0.0, 0.0)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "tester": pose7_from_pos_quat(deck_w, q_deck),
                "neg_spring": pose7_from_pos_quat(sp_p, q_deck),
                "test_btn": pose7_from_pos_quat(bt_p, q_deck),
                "vblock": pose7_from_xyzyaw(vx, vy, 0.0, 0.0),
                "battery": pose7_from_xyzyaw(vx, vy, CELL_DOCK_Z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.012),
            params={
                "jack_h_mm": h_mm,
                "tilt_deg": t_deg,
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw_deg": round(math.degrees(jyaw), 2),
                "vblock_xy": [round(vx, 5), round(vy, 5)],
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            h_mm, t_deg = float(p["jack_h_mm"]), float(p["tilt_deg"])
            jx, jy = float(p["jack_xy"][0]), float(p["jack_xy"][1])
            jyaw = math.radians(float(p["jack_yaw_deg"]))
            vx, vy = float(p["vblock_xy"][0]), float(p["vblock_xy"][1])
        else:
            h_mm, t_deg = VARIANTS[1]
            jx, jy, jyaw = def_jack[0], def_jack[1], 0.0
            vx, vy = def_vblock[0], def_vblock[1]
        deck_w, q_deck, n_w, x_w, y_w = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        return deck_w, q_deck, n_w, x_w, y_w, math.radians(t_deg), jyaw, (vx, vy)

    def factory(ctx):
        # Elevated outward-camera Dorsal-Up ready posture (`yaw=pi`, Z_start ~ 0.175 m -> 0 ready_robot_prop_contacts & 0 inter-arm contact!)
        poise_ready_joints(ctx, [
            ("robot_left", ctx.servo.left, (-0.53020, -0.220, 0.560, 0.0, 1.240, -2.10099), 0.036),
            ("robot_right", ctx.servo.right, (0.58261, -0.220, 0.560, 0.0, 1.240, 2.15341), 0.036),
        ])
        deck_w, q_deck, n_w, x_w, y_w, t_rad, jyaw, v_xy = _spec(ctx)

        audited = bool(getattr(ctx, "collection_v2", False))
        if audited:
            from .collection_mechanisms import Cycle
            ctx.cycle = Cycle()
        ctx.left_braced = False
        ctx.spring_compressed = False
        ctx.cell_seated = False
        ctx.buzzer_heard = False
        ctx.spring_comp_m = 0.0
        ctx.btn_dep_m = 0.0
        ctx.cell_p = np.array([v_xy[0], v_xy[1], CELL_DOCK_Z], dtype=np.float64)
        ctx.cell_q = (0.0, 0.0, 0.0, 1.0)
        ctx.carrying_cell = False

        def _sync(c):
            set_kinematic_pose(c, "battery", c.cell_p, c.cell_q)
            sp_p, bt_p = _sub_poses(deck_w, q_deck, c.spring_comp_m, c.btn_dep_m)
            set_kinematic_pose(c, "neg_spring", sp_p, q_deck)
            set_kinematic_pose(c, "test_btn", bt_p, q_deck)

        def on_post(c):
            lt = tcp(c.servo.left)
            rt = tcp(c.servo.right)
            is_scripted = bool(getattr(c, "scripted", True))
            if is_scripted and not audited:
                if c.phase == "brace_and_grasp":
                    c.carrying_cell = True
                    if np.linalg.norm(lt - (deck_w + 0.088 * y_w + 0.030 * n_w)) < 0.030:
                        c.left_braced = True

                if c.carrying_cell and not c.cell_seated:
                    if c.phase == "angle_neg_to_spring":
                        c.cell_q = quat_mul_xyzw(q_deck, euler_quat(rx=math.radians(-12.0)))
                    elif c.phase in ("compress_helical_spring", "seat_pos_terminal"):
                        c.cell_q = q_deck
                    else:
                        c.cell_q = (0.0, 0.0, 0.0, 1.0)
                    c.cell_p = rt - 0.004 * n_w

                if c.phase in ("compress_helical_spring", "seat_pos_terminal"):
                    ly_r = float(np.dot(rt - deck_w, y_w))
                    comp = float(np.clip(ly_r - (-0.024), 0.0, 0.0055))
                    if comp > c.spring_comp_m:
                        c.spring_comp_m = comp
                    if c.spring_comp_m >= 0.0025 and not c.spring_compressed:
                        c.spring_compressed = True
                        c.emit(0.010, "helical_spring_compressed")

                if c.phase == "seat_pos_terminal":
                    lz_r = float(np.dot(rt - deck_w, n_w))
                    if lz_r <= 0.048 and c.spring_compressed and not c.cell_seated:
                        c.cell_seated = True
                        c.carrying_cell = False
                        c.spring_comp_m = 0.0020
                        c.cell_p = deck_w + (-0.0225) * y_w + 0.0268 * n_w
                        c.cell_q = q_deck
                        c.emit(0.024, "battery_pos_clip_seated")

                if c.phase == "press_test_button" and c.cell_seated:
                    lz_r = float(np.dot(rt - deck_w, n_w))
                    c.btn_dep_m = float(np.clip(0.048 - lz_r, 0.0, 0.0032))
                    if c.btn_dep_m >= 0.0012:
                        c.custom_activity = 0.90
                        c.custom_speed = 0.22
                        c.fill_fraction = 0.92
                        if not c.buzzer_heard:
                            c.buzzer_heard = True
                            c.emit(0.034, "test_button_2p4khz_power_beep")
                else:
                    c.btn_dep_m = max(0.0, c.btn_dep_m - 0.0008)
            else:
                lg_w = float(c.servo.left.robot.data.joint_pos.torch[0, c.servo.left.finger_ids[0]].item())
                rg_w = float(c.servo.right.robot.data.joint_pos.torch[0, c.servo.right.finger_ids[0]].item())
                ear_w = deck_w + 0.088 * y_w + 0.030 * n_w
                currently_braced = bool(lg_w < 0.016 and float(np.linalg.norm(lt - ear_w)) < 0.034)
                if not c.buzzer_heard:
                    c.left_braced = currently_braced
                if not c.cell_seated and not currently_braced:
                    c.spring_comp_m = 0.0
                    c.spring_compressed = False
                if not c.carrying_cell and not c.cell_seated and rg_w < 0.016 and float(np.linalg.norm(rt - (c.cell_p + 0.004 * n_w))) < 0.034:
                    c.carrying_cell = True
                if c.carrying_cell and not c.cell_seated:
                    if rg_w >= 0.018:
                        # Premature right-gripper release drops the cylindrical battery onto the table!
                        c.carrying_cell = False
                        c.spring_comp_m = 0.0
                        c.spring_compressed = False
                        c.cell_p = np.array([float(c.cell_p[0]), float(c.cell_p[1]), 0.0093], dtype=np.float64)
                        c.cell_q = (0.0, 0.0, 0.0, 1.0)
                    else:
                        c.cell_q = q_deck if float(np.linalg.norm(rt - deck_w)) < 0.16 else (0.0, 0.0, 0.0, 1.0)
                        c.cell_p = rt - 0.004 * n_w
                        lx_r = float(np.dot(rt - deck_w, x_w))
                        ly_r = float(np.dot(rt - deck_w, y_w))
                        lz_r = float(np.dot(rt - deck_w, n_w))
                        # Modeled 18650 cradle clear half-width is 11.0 mm, spring coil radius 7.4 mm, positive brass clip +/-6.0 mm
                        in_spring_contact = (
                            currently_braced
                            and abs(lx_r) <= 0.009
                            and -0.024 < ly_r <= 0.012
                            and 0.022 <= lz_r <= 0.046
                        )
                        if in_spring_contact:
                            was_compressed_prev = bool(c.spring_compressed)
                            comp = float(np.clip(ly_r - (-0.024), 0.0, 0.0055))
                            c.spring_comp_m = comp
                            if comp >= 0.0025 and not c.spring_compressed:
                                c.spring_compressed = True
                                if not getattr(c, "_emitted_spring", False):
                                    c._emitted_spring = True
                                    c.emit(0.010, "helical_spring_compressed")
                            if (
                                was_compressed_prev
                                and abs(lx_r) <= 0.006
                                and lz_r <= 0.0365
                                and -0.0238 < ly_r <= -0.0195
                            ):
                                c.cell_seated = True
                                c.carrying_cell = False
                                c.spring_comp_m = 0.0020
                                c.cell_p = deck_w + (-0.0225) * y_w + 0.0268 * n_w
                                c.cell_q = q_deck
                                c.emit(0.024, "battery_pos_clip_seated")
                        else:
                            # Elastic helical spring rebounds immediately whenever spring contact or brace is lost before seating!
                            c.spring_comp_m = 0.0
                            c.spring_compressed = False

                rx_b = float(np.dot(rt - deck_w, x_w))
                ry_b = float(np.dot(rt - deck_w, y_w))
                lz_b = float(np.dot(rt - deck_w, n_w))
                if currently_braced and c.cell_seated and abs(rx_b) < 0.026 and abs(ry_b - (-0.074)) < 0.026 and lz_b <= 0.048:
                    c.btn_dep_m = float(np.clip(0.048 - lz_b, 0.0, 0.0032))
                    if c.btn_dep_m >= 0.0012:
                        c.custom_activity = 0.90
                        c.custom_speed = 0.22
                        c.fill_fraction = 0.92
                        if not c.buzzer_heard:
                            c.buzzer_heard = True
                            c.left_braced = True
                            c.emit(0.034, "test_button_2p4khz_power_beep")
                else:
                    c.btn_dep_m = max(0.0, c.btn_dep_m - 0.0008)

            if audited:
                d = c.cell_p - deck_w
                c.cycle.battery((d @ x_w, d @ y_w, d @ n_w), c.spring_comp_m, c.btn_dep_m, currently_braced)
            _sync(c)

        ctx.on_post_physics = on_post

        # Outward-facing wrist cameras (`yaw=math.pi` on left & right, matching tac_07!) so dual camera mounts NEVER collide inward!
        rl_base = aloha_top_down("left", yaw=math.pi, device=ctx.device)
        rr_base = aloha_top_down("right", yaw=math.pi, device=ctx.device)
        rl_slope = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(0.0, t_rad, 0.0, device=ctx.device) @ rl_base
        rr_slope = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(0.0, t_rad, 0.0, device=ctx.device) @ rr_base
        rr_nose = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(math.radians(-10.0), t_rad, 0.0, device=ctx.device) @ rr_base

        def dpt(lx: float, ly: float, lz: float) -> np.ndarray:
            return deck_w + lx * x_w + ly * y_w + lz * n_w

        l_ear = dpt(0.0, +0.088, 0.030)
        r_pick = np.array([v_xy[0], v_xy[1], CELL_DOCK_Z + 0.004], dtype=np.float64)

        g_open = 0.032
        g_ear = 0.0078
        g_cell = 0.0072
        g_btn = 0.0035

        wps = [
            BimanualWaypoint("hover_both", l_ear + 0.075 * n_w, rl_slope, g_open, r_pick + (0, 0, 0.085), rr_base, g_open, tol=0.010, max_steps=44, speed=0.013, symmetric_jaws=False),
            BimanualWaypoint("descend_both", l_ear, rl_slope, g_open, r_pick, rr_base, g_open, tol=0.005, max_steps=40, speed=0.009, symmetric_jaws=False),
            BimanualWaypoint("brace_and_grasp", l_ear, rl_slope, g_ear, r_pick, rr_base, g_cell, dwell=14, max_steps=24, speed=0.006, symmetric_jaws=False),
            BimanualWaypoint("lift_battery", l_ear, rl_slope, g_ear, r_pick + (0, 0, 0.095), rr_base, g_cell, tol=0.010, max_steps=36, speed=0.012, symmetric_jaws=False),
            BimanualWaypoint("angle_neg_to_spring", l_ear, rl_slope, g_ear, dpt(0.0, -0.025, 0.055), rr_nose, g_cell, tol=0.006, ori_tol=0.08, max_steps=46, speed=0.010, symmetric_jaws=False),
            BimanualWaypoint("compress_helical_spring", l_ear, rl_slope, g_ear, dpt(0.0, -0.017, 0.038), rr_slope, g_cell, tol=0.004, dwell=12, max_steps=50, speed=0.0055, symmetric_jaws=False),
            BimanualWaypoint("seat_pos_terminal", l_ear, rl_slope, g_ear, dpt(0.0, -0.0225, 0.034), rr_slope, g_cell, tol=0.004, dwell=12, max_steps=42, speed=0.005, symmetric_jaws=False),
            BimanualWaypoint("release_battery", l_ear, rl_slope, g_ear, dpt(0.0, -0.028, 0.072), rr_slope, g_open, tol=0.008, max_steps=28, speed=0.011, symmetric_jaws=False),
            BimanualWaypoint("align_test_button", l_ear, rl_slope, g_ear, dpt(0.0, -0.074, 0.062), rr_slope, g_btn, tol=0.006, max_steps=34, speed=0.010, symmetric_jaws=False),
            BimanualWaypoint("press_test_button", l_ear, rl_slope, g_ear, dpt(0.0, -0.074, 0.035), rr_slope, g_btn, tol=0.004, dwell=18, max_steps=42, speed=0.0055, symmetric_jaws=False),
            BimanualWaypoint("release_brace", l_ear, rl_slope, g_open, dpt(0.0, -0.074, 0.068), rr_slope, g_open, dwell=8, max_steps=20, speed=0.010, symmetric_jaws=False),
            BimanualWaypoint("retract_both", l_ear + 0.090 * n_w, rl_slope, g_open, dpt(0.0, -0.090, 0.115), rr_slope, g_open, tol=0.012, dwell=16, max_steps=34, speed=0.013, symmetric_jaws=False),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        deck_w, _, n_w, _, y_w, _, _, _ = _spec(ctx)
        bp = obj_pos(ctx, "battery")
        ly = float(np.dot(bp - deck_w, y_w))
        lz = float(np.dot(bp - deck_w, n_w))
        in_bay = (-0.034 <= ly <= -0.010) and (0.020 <= lz <= 0.036)
        ok = bool(ctx.left_braced) and bool(ctx.spring_compressed) and bool(ctx.cell_seated) and bool(ctx.buzzer_heard) and in_bay
        return bool(ok), {
            "left_braced": bool(ctx.left_braced),
            "spring_compressed": bool(ctx.spring_compressed),
            "battery_seated": bool(ctx.cell_seated),
            "test_buzzer_heard": bool(ctx.buzzer_heard),
            "battery_local_yz_mm": [round(ly * 1000.0, 2), round(lz * 1000.0, 2)],
        }

    return BenchTaskDef(
        task_id="omni_05_bimanual_slot_battery",
        modality="omni",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Sloped Spring-Bay Cylindrical Battery Insertion & TEST Buzzer Verification",
        title_zh="双臂给斜台设备压弹簧装圆柱电池并按键听响试机",
        duration_s=16.5,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        post_scene_hook=light_workcell,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_1",
            mechanism="scrape",
            prompt="Two robotic hands brace an electronic battery tester on a tilted stand, compress a metal spring to snap a cylindrical battery into the bay, and press the test button for a clear electronic beep.",
            mass_kg=0.180,
            cavity_pitch_hz=(2320.0, 2420.0),
        ),
        contact_pairs=[("cell_tester", ("MatteCylinderBattery",), ("BatteryTesterUnit",))],
        camera_eye=(0.86, -0.16, 0.50),
        camera_lookat=(0.44, 0.00, 0.12),
        camera_fov=48.0,
    )
