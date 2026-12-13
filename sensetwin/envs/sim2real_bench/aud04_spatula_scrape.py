"""A04 (`aud_04_spatula_scrape`): Thin-blade stainless spatula acoustic grazing touch-down
and continuous floor-scrape patty transfer across T01 matte stoneware plates with hidden height pads."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import ASSET_OUT_DIR, MeshAsset, bind_pbr_material
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from .servos import top_down_franka
from .sim26_common import add_vis_cylinder, sim26_rigid_cfg
from .tac_01_fragile_chip import PLATE_FLOOR_Z, _plate
from .task_kit import FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw, poise_ready, quat_rotate_vec

TASK_ID = "aud_04_spatula_scrape"

# 4 hidden black silicone riser pad thicknesses under the source stoneware plate skirt (0 / 4 / 8 / 12 mm)
HIDDEN_PADS_MM: tuple[float, ...] = (8.0, 0.0, 12.0, 4.0)

# Spatula geometry constants (in local Spatula frame with square wood handle centered at origin):
# True vertical-step L-neck (-46 mm at X=+0.092) + 56 mm long U-basket blade scoops Ø44 mm patty in mid-plate!
BLADE_Z_OFFSET = -0.0460   # Blade bottom plane Z in local frame when level
BLADE_TIP_X = +0.144       # 46 mm compact rounded-clearance blade leading edge X in local frame
HANDLE_REST_Z = 0.050      # Horizontal handle center height on cradle (clears -46 mm offset blade above table!)


def _beech_patty_texture() -> Path:
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_OUT_DIR / "aud04_beech_patty_512.png"
    if path.is_file():
        return path
    rng = np.random.default_rng(4041)
    n = 512
    y, x = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    grain = gaussian_filter(rng.standard_normal((n, n)), (1.8, 22.0))
    grain = (grain - grain.mean()) / (grain.std() + 1e-8)
    fleck = gaussian_filter(rng.standard_normal((n, n)), (0.9, 5.5))
    base = np.array([212.0, 174.0, 126.0])[None, None, :]
    rgb = base + 8.5 * grain[..., None] + 4.0 * fleck[..., None]
    tmp = path.with_suffix(f".{os.getpid()}.png")
    Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(tmp)
    os.replace(tmp, path)
    return path


_A04_CACHE: dict[int, tuple[str, str, str, str, str, str]] = {}


def _make_a04_assets(variant_id: int) -> tuple[str, str, str, str, str, str]:
    vid = int(variant_id) % len(HIDDEN_PADS_MM)
    if vid in _A04_CACHE:
        return _A04_CACHE[vid]

    pad_mm = HIDDEN_PADS_MM[vid]
    pad_h = max(0.0006, pad_mm / 1000.0)

    # 1. Reuse exact T01 8-inch turned matte stoneware shallow plates (dark source + white target)
    src_plate_usd = _plate("Aud04SourcePlate", dark=True)
    tgt_plate_usd = _plate("Aud04TargetPlate", dark=False)

    # 2. Hidden matte-black silicone riser pad (Ø168 mm, recessed inside Ø172 mm plate foot skirt!)
    pad = MeshAsset(f"HiddenSiliconePad_v{vid}", kinematic=True)
    m_sil = pad.mat("black_silicone", (0.09, 0.095, 0.10), roughness=0.92)
    add_vis_cylinder(pad, "pad_disc", (0.0, 0.0, 0.5 * pad_h), 0.083, pad_h, m_sil, bevel=0.0004)
    pad.add_col_cylinder("col_pad", (0.0, 0.0, 0.5 * pad_h), 0.083, pad_h)
    pad_usd = pad.export(f"aud04_hidden_pad_v{vid}")

    # 3. Matte beechwood thin round patty (Ø44 x 8.2 mm, higher plate friction 0.62 vs slick 0.05 steel blade -> climbs blade in mid-plate!)
    pt = MeshAsset("BeechThinPatty", mass_kg=0.026)
    pt.set_friction(0.62, 0.50, 0.0)
    m_beech = bind_pbr_material(pt.stage, f"{pt.mat_root}/Beech", (0.72, 0.55, 0.36), texture_file=_beech_patty_texture(), roughness=0.72)
    # The turned beech disc has a recessed underside around an integral
    # circular foot. Both the rest surface and the lip are collision geometry.
    r_p, h_p = 0.022, 0.0082
    prof_p = [
        (0.0, 0.0), (0.0075, 0.0), (0.0085, 0.0010),
        (0.0085, 0.0052), (0.0185, 0.0052), (r_p, 0.0061),
        (r_p, h_p - 0.0008), (r_p - 0.0008, h_p), (0.0, h_p),
    ]
    pt.add_lathe("patty_vis", prof_p, m_beech, segments=48)
    pt.add_col_cylinder("foot", (0, 0, 0.0026), 0.0081, 0.0052)
    pt.add_col_cylinder("lower_face", (0, 0, 0.00565), 0.0185, 0.0009)
    pt.add_col_cylinder("edge", (0, 0, 0.00715), r_p, 0.0021)
    patty_usd = pt.export("aud04_beech_patty_v34")

    # Slotted stainless-steel turner with a dropped neck and a wooden handle.
    sp = MeshAsset("ThinSteelSpatula", mass_kg=0.062)
    sp.set_friction(0.08, 0.06, 0.0)
    m_steel = sp.mat("brushed_304_steel", (0.77, 0.79, 0.82), roughness=0.27, metallic=0.91)
    m_walnut = sp.mat("wood_handle", (0.36, 0.23, 0.14), roughness=0.64)
    m_rivet = sp.mat("brass_rivet", (0.82, 0.70, 0.42), roughness=0.32, metallic=0.88)

    # Square wooden handle centered at (0, 0, 0): 88 x 22 x 14 mm + snug 23.2 mm bolster saddle (<2 deg pitch play!)
    sp.add_beveled_box("handle_wood", (0.0, 0.0, 0.0), (0.088, 0.022, 0.014), m_walnut, bevel=0.0022)
    sp.add_col_box("col_handle", (0.0, 0.0, 0.0), (0.088, 0.022, 0.014))
    for bx_g, btag in ((-0.0142, "rear"), (+0.0142, "front")):
        sp.add_beveled_box(f"bolster_{btag}", (bx_g, 0.0, 0.0), (0.0052, 0.038, 0.030), m_walnut, bevel=0.0012)
        sp.add_col_box(f"col_bolster_{btag}", (bx_g, 0.0, 0.0), (0.0052, 0.038, 0.030))
    for rx in (-0.026, +0.026):
        add_vis_cylinder(sp, f"rivet_{'a' if rx < 0 else 'b'}", (rx, 0.0, 0.0), 0.0026, 0.0146, m_rivet)

    # True L-neck offset tang: horizontal upper stem at Z=0 + 36 mm rear backrest at X=+0.098
    sp.add_beveled_box("tang_upper", (0.071, 0.0, 0.0), (0.056, 0.016, 0.0034), m_steel, bevel=0.0008)
    sp.add_col_box("col_tang_upper", (0.071, 0.0, 0.0), (0.054, 0.016, 0.0034))
    sp.add_beveled_box("tang_drop", (0.098, 0.0, -0.0225), (0.0030, 0.036, 0.046), m_steel, bevel=0.0008)
    sp.add_beveled_box("rear_lip", (0.098, 0.0, BLADE_Z_OFFSET + 0.0120), (0.0026, 0.060, 0.023), m_steel, bevel=0.0004)
    sp.add_col_box("col_rear_lip", (0.098, 0.0, BLADE_Z_OFFSET + 0.0185), (0.0030, 0.060, 0.036))
    # Shallow side lips retain the disc during carry. An open front section
    # gives the bevel room to climb onto the continuous steel blade.
    for sy, side in ((-0.031, "r"), (0.031, "l")):
        center = (0.113, sy, BLADE_Z_OFFSET + 0.0032)
        size = (0.030, 0.0018, 0.0058)
        sp.add_beveled_box(f"blade_side_{side}", center, size, m_steel, bevel=0.0004)
        sp.add_col_box(f"col_side_{side}", center, size)
    # The two sides of the slotted turner slide under the recessed underside
    # while the central slot clears the foot. The solid heel supports the load.
    blade_z = BLADE_Z_OFFSET + 0.00023
    for label, cx, cy, dx, dy in (
        ("heel", 0.104, 0.0, 0.012, 0.064),
        ("left_tine", 0.127, 0.024, 0.034, 0.016),
        ("right_tine", 0.127, -0.024, 0.034, 0.016),
    ):
        sp.add_beveled_box(label, (cx, cy, blade_z), (dx, dy, 0.00046), m_steel, bevel=0.00016)
        sp.add_col_box("col_" + label, (cx, cy, blade_z), (dx, dy, 0.00046))
    spatula_usd = sp.export("aud04_thin_spatula_v56")

    # 5. Stainless & Matte-Black Desktop Spatula Rest Cradle (symmetric 43 mm pillars hold handle dead-level at Z=0.050 m!)
    rk = MeshAsset("SpatulaRestRack", kinematic=True)
    m_base = rk.mat("rack_base", (0.16, 0.17, 0.19), roughness=0.62)
    m_rk_steel = rk.mat("rack_brushed_steel", (0.76, 0.78, 0.81), roughness=0.28, metallic=0.90)
    rk.add_beveled_box("base_bar", (0.0, 0.0, 0.004), (0.105, 0.056, 0.008), m_base, bevel=0.0015)
    rk.add_col_box("col_base", (0.0, 0.0, 0.004), (0.105, 0.056, 0.008))
    for sx_p, ptag in ((-0.036, "rear"), (+0.036, "front")):
        rk.add_beveled_box(f"{ptag}_cradle", (sx_p, 0.0, 0.025), (0.010, 0.038, 0.036), m_rk_steel, bevel=0.0012)
        rk.add_col_box(f"col_{ptag}", (sx_p, 0.0, 0.025), (0.010, 0.038, 0.036))
        for sy, tag in ((-0.016, "r"), (+0.016, "l")):
            rk.add_beveled_box(f"{ptag}_cheek_{tag}", (sx_p, sy, 0.048), (0.010, 0.004, 0.012), m_rk_steel, bevel=0.0008)
            rk.add_col_box(f"col_{ptag}_cheek_{tag}", (sx_p, sy, 0.048), (0.010, 0.004, 0.012))
    rack_usd = rk.export("aud04_spatula_rack_v4")

    _A04_CACHE[vid] = (pad_usd, src_plate_usd, tgt_plate_usd, patty_usd, spatula_usd, rack_usd)
    return _A04_CACHE[vid]


def spatula_scrape() -> BenchTaskDef:
    def_src = (0.495, -0.075)
    def_tgt = (0.495, +0.165)
    def_rack = (0.375, -0.245)

    def entities_variant(vid: int = 0):
        v = int(vid) % len(HIDDEN_PADS_MM)
        pad_h = HIDDEN_PADS_MM[v] / 1000.0
        pad_usd, src_usd, tgt_usd, patty_usd, spat_usd, rack_usd = _make_a04_assets(v)
        return {
            "riser_pad": sim26_rigid_cfg("HiddenSiliconePad", pad_usd, (def_src[0], def_src[1], 0.0), task_id=TASK_ID, slot="riser_pad", kinematic=True),
            "source_plate": sim26_rigid_cfg("Aud04SourcePlate", src_usd, (def_src[0], def_src[1], pad_h), task_id=TASK_ID, slot="source_plate", kinematic=True),
            "target_plate": sim26_rigid_cfg("Aud04TargetPlate", tgt_usd, (def_tgt[0], def_tgt[1], 0.0), task_id=TASK_ID, slot="target_plate", kinematic=True),
            "patty": sim26_rigid_cfg("BeechThinPatty", patty_usd, (def_src[0], def_src[1], pad_h + PLATE_FLOOR_Z + 0.0003), task_id=TASK_ID, slot="patty", linear_damping=0.8, angular_damping=1.0),
            "spatula_rack": sim26_rigid_cfg("SpatulaRestRack", rack_usd, (def_rack[0], def_rack[1], 0.0), task_id=TASK_ID, slot="spatula_rack", kinematic=True),
            "spatula": sim26_rigid_cfg("ThinSteelSpatula", spat_usd, (def_rack[0], def_rack[1], HANDLE_REST_Z), task_id=TASK_ID, slot="spatula", anchor="center", linear_damping=0.8, angular_damping=1.8),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        # The mesh thickness is fixed at scene creation. Recess its base so the
        # top supports the plate at the sampled height, including flush at zero.
        pad_mm = HIDDEN_PADS_MM[int(variant_id) % len(HIDDEN_PADS_MM)]
        mesh_pad_height = max(0.0006, pad_mm / 1000.0)
        extra_pad_m = float(rng.choice([0.0, 0.004, 0.008, 0.012])) if variant_id == 0 else (pad_mm / 1000.0)
        sx = def_src[0] + float(rng.uniform(-0.008, 0.008))
        sy = def_src[1] + float(rng.uniform(-0.008, 0.008))
        tx = def_tgt[0] + float(rng.uniform(-0.008, 0.008))
        ty = def_tgt[1] + float(rng.uniform(-0.008, 0.008))
        px = sx + float(rng.uniform(-0.0025, 0.0025))
        py = sy + float(rng.uniform(-0.0025, 0.0025))
        rx = def_rack[0] + float(rng.uniform(-0.006, 0.006))
        ry = def_rack[1] + float(rng.uniform(-0.006, 0.006))
        return EpisodeSpec(
            seed=seed,
            variant_id=int(variant_id) % len(HIDDEN_PADS_MM),
            entity_poses={
                "riser_pad": pose7_from_xyzyaw(sx, sy, extra_pad_m - mesh_pad_height, 0.0),
                "source_plate": pose7_from_xyzyaw(sx, sy, extra_pad_m, 0.0),
                "target_plate": pose7_from_xyzyaw(tx, ty, 0.0, 0.0),
                "patty": pose7_from_xyzyaw(px, py, extra_pad_m + PLATE_FLOOR_Z + 0.0003, float(rng.uniform(-math.pi, math.pi))),
                "spatula_rack": pose7_from_xyzyaw(rx, ry, 0.0, 0.0),
                "spatula": pose7_from_xyzyaw(rx, ry, HANDLE_REST_Z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.018),
            params={
                "src_xy": [round(sx, 5), round(sy, 5)],
                "tgt_xy": [round(tx, 5), round(ty, 5)],
                "patty_xy": [round(px, 5), round(py, 5)],
                "rack_xy": [round(rx, 5), round(ry, 5)],
                "hidden_pad_m": round(extra_pad_m, 4),
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "src_xy" in spec.params:
            p = spec.params
            return (
                (float(p["src_xy"][0]), float(p["src_xy"][1])),
                (float(p["tgt_xy"][0]), float(p["tgt_xy"][1])),
                (float(p["patty_xy"][0]), float(p["patty_xy"][1])),
                (float(p["rack_xy"][0]), float(p["rack_xy"][1])),
                float(p["hidden_pad_m"]),
            )
        return def_src, def_tgt, def_src, def_rack, 0.008

    def factory(ctx):
        s_xy, t_xy, p_xy, r_xy, _ = _spec(ctx)

        # Pick from rack along +X (yaw=0), then scrape directly +Y (yaw=+pi/2) across SourcePlate -> TargetPlate at X~0.495!
        r_pick = top_down_franka(yaw=0.0, device=ctx.device)
        grazing_deg = 2.0
        grazing_rad = math.radians(grazing_deg)
        r_graze_y = top_down_franka(yaw=0.5 * math.pi, roll=-grazing_rad, device=ctx.device)
        r_clear_y = top_down_franka(yaw=0.5 * math.pi, roll=math.radians(+7.5), device=ctx.device)
        r_place = top_down_franka(yaw=0.0, pitch=math.radians(5.0), device=ctx.device)
        r_carry_y = top_down_franka(yaw=0.5 * math.pi, roll=math.radians(+16.0), device=ctx.device)
        poise_ready(ctx, [(ctx.servo, (0.44, -0.10, 0.245), top_down_franka(yaw=0.20 * math.pi, device=ctx.device), 0.038)], franka_joint_noise=True)

        # Nominal grasp-to-tip offsets for the approach. Contact sets the working height.
        tip_dz = -BLADE_TIP_X * math.sin(grazing_rad) + BLADE_Z_OFFSET * math.cos(grazing_rad)
        tip_dy = +0.1360

        GRASP_DZ = -0.004
        floor_min_handle_z = (0.0 + PLATE_FLOOR_Z - 0.015) - tip_dz + GRASP_DZ
        ctx.latched_handle_z = None
        ctx.latch_z0 = None
        ctx.landing_heard = False
        ctx.glide_y = None
        ctx.scoop_tx = None
        ctx.scoop_ty = None
        ctx.scrape_contact_steps = 0
        ctx.peak_scrape_force_n = 0.0
        ctx.scrape_forces = []
        prev_sp_pos = None
        trace = os.environ.get("A04_TRACE") == "1"
        last_phase = None

        # Center scrape X on patty (clamped within +/-2.5 mm of s_xy[0]) so Ø44 mm patty always enters dead-center inside 58 mm mouth!
        scrape_x = float(np.clip(p_xy[0], s_xy[0] - 0.0025, s_xy[0] + 0.0025))
        y_entry_handle = (s_xy[1] - 0.029) - tip_dy
        y_scoop_handle = (s_xy[1] + 0.0740) - tip_dy

        def on_post(c):
            nonlocal prev_sp_pos, last_phase
            sp_p = obj_pos(c, "spatula")
            sp_q = obj_quat_xyzw(c, "spatula")
            inverse_q = sp_q * np.array([-1., -1., -1., 1.])
            patty = obj_pos(c, "patty")
            on_blade = quat_rotate_vec(inverse_q, patty - sp_p)
            v_sp = 0.0 if prev_sp_pos is None else float(np.linalg.norm(sp_p - prev_sp_pos) / max(c.dt, 1e-4))
            prev_sp_pos = sp_p.copy()
            f_plate = float(c.pair_forces.get("blade_plate", 0.0))
            tp_now = c.servo.tool_pos()[0].detach().cpu().numpy()
            cur_tx, cur_ty, cur_tz = float(tp_now[0]), float(tp_now[1]), float(tp_now[2])
            if trace and (last_phase != c.phase or c.step_idx % 8 == 0 or f_plate > 9):
                tip = sp_p + quat_rotate_vec(sp_q, (BLADE_TIP_X, 0., BLADE_Z_OFFSET))
                print(f"[A04] {c.step_idx} {c.phase} local={np.round(on_blade*1000,1)} patty={np.round(patty*1000,1)} tip={np.round(tip*1000,1)} F={f_plate:.2f}", flush=True)
            last_phase = c.phase
            is_scripted = bool(getattr(c, "scripted", True))
            if (c.phase in ("set_on_target", "withdraw_blade") or not is_scripted) and not c.landing_heard and c.pair_forces.get("patty_target", 0.0) > 0.06:
                c.emit(0.016, "patty_landed_on_stoneware")
                c.landing_heard = True
            if c.phase in ("acoustic_touchdown", "scoop_slide_under") or not is_scripted:
                c.peak_scrape_force_n = max(c.peak_scrape_force_n, f_plate)
                if os.environ.get("A04_TRACE") == "1" and f_plate > 0.05:
                    pp_t = obj_pos(c, "patty")
                    print(f"[BEG TR n={len(c.scrape_forces):02d} {c.phase[:6]} ty={cur_ty:.4f} tz={cur_tz:.4f} hz={(c.latched_handle_z or 0):.4f} fp={f_plate:.2f} p=({pp_t[0]:.3f},{pp_t[1]:.3f},{pp_t[2]:.4f})]", flush=True)

            if (c.phase in ("acoustic_touchdown", "scoop_slide_under") or not is_scripted) and c.latched_handle_z is None and f_plate >= 0.15 and cur_tz <= 0.105:
                c.latch_z0 = cur_tz
                c.glide_y = cur_ty
                c.latched_handle_z = cur_tz - 0.00072
                c.emit(0.010, "blade_grazing_onset")

            if (c.phase in ("acoustic_touchdown", "scoop_slide_under") or not is_scripted) and f_plate > 0.06:
                c.scrape_contact_steps += 1
                c.scrape_forces.append(f_plate)
                c.custom_activity = float(np.clip(0.55 + 0.12 * f_plate, 0.55, 0.96))
                c.custom_speed = float(np.clip(max(v_sp, 0.07), 0.05, 0.28))
            if c.latched_handle_z is not None and c.phase == "scoop_slide_under":
                # Integrate the measured normal force instead of treating the
                # first transient contact as a calibrated plate height.
                advance = cur_ty - y_entry_handle
                if f_plate > 1.7:
                    dz = min(0.00032, (f_plate - 1.7) * 0.000085)
                elif f_plate < 0.40:
                    dz = -0.000045
                else:
                    dz = 0.0
                c.latched_handle_z = float(np.clip(c.latched_handle_z + dz,
                                                    c.latch_z0 - 0.006, c.latch_z0 + 0.004))
                tip = sp_p + quat_rotate_vec(sp_q, (BLADE_TIP_X, 0.0, BLADE_Z_OFFSET))
                step_y = 0.00015 if advance < 0.010 else 0.00050
                c.glide_y = min(cur_ty + 0.0025, c.glide_y + step_y)
                seated = (0.110 < on_blade[0] < 0.132 and abs(on_blade[1]) < 0.014
                          and BLADE_Z_OFFSET - 0.006 < on_blade[2] < BLADE_Z_OFFSET + 0.010)
                end_of_stroke = tip[1] >= s_xy[1] + 0.083
                if c.scoop_ty is None and (seated or end_of_stroke):
                    c.scoop_tx = cur_tx
                    c.scoop_ty = cur_ty

        ctx.on_post_physics = on_post

        def td_pos(c):
            if c.latched_handle_z is not None:
                return c.servo.tool_pos()[0].detach().cpu().numpy()
            return np.array([scrape_x, y_entry_handle, floor_min_handle_z], dtype=np.float64)

        def glide_pos(c):
            tp_c = c.servo.tool_pos()[0].detach().cpu().numpy()
            if c.scoop_ty is not None:
                return tp_c
            if c.latched_handle_z is None:
                return np.array([scrape_x, y_entry_handle, max(floor_min_handle_z, tp_c[2] - 0.00075)])
            hz = c.latched_handle_z
            gy = c.glide_y
            sp_q = obj_quat_xyzw(c, "spatula")
            center = obj_pos(c, "spatula") + quat_rotate_vec(sp_q, (0.132, 0.0, BLADE_Z_OFFSET))
            x_err = np.clip(obj_pos(c, "patty")[0] - center[0], -0.009, 0.009)
            gx = np.clip(tp_c[0] + 0.45 * x_err, scrape_x - 0.018, scrape_x + 0.018)
            return np.array([gx, gy, hz], dtype=np.float64)

        def clear_rim_pos(c):
            lx = c.scoop_tx if c.scoop_tx is not None else scrape_x
            ly = (c.scoop_ty if c.scoop_ty is not None else y_scoop_handle)
            sz = (c.latch_z0 if c.latch_z0 is not None else 0.084) + 0.055
            return np.array([lx, ly, sz], dtype=np.float64)

        def lift_pos(c):
            lx = c.scoop_tx if c.scoop_tx is not None else scrape_x
            ly = (c.scoop_ty if c.scoop_ty is not None else y_scoop_handle) + 0.005
            return np.array([lx, ly, 0.165], dtype=np.float64)

        def place_blade_tip(y_offset, tip_height, x_offset=0.0, withdraw=False):
            desired = np.array([t_xy[0] + x_offset, t_xy[1] + y_offset, tip_height], dtype=np.float64)

            trim = np.zeros(3)
            start_step = None
            start_tip = None

            def target(c):
                nonlocal start_step, start_tip
                tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
                tip = obj_pos(c, "spatula") + quat_rotate_vec(obj_quat_xyzw(c, "spatula"), (BLADE_TIP_X, 0.0, BLADE_Z_OFFSET))
                waypoint = desired
                if withdraw:
                    if start_step is None:
                        start_step, start_tip = c.step_idx, tip.copy()
                        trim[2] = getattr(c, "setdown_trim_z", 0.0)
                    # A continuous path keeps the fork from rocking the disc
                    # as the servo changes from vertical to horizontal motion.
                    u = min((c.step_idx - start_step) / 95.0, 1.0)
                    blend = u*u*(3.0 - 2.0*u)
                    waypoint = start_tip + blend * (desired - start_tip)
                error = waypoint - tip
                # Take up the steady servo deflection during the low-speed
                # placement. Keep the trim bounded during the long transfer.
                if abs(error[2]) < 0.012:
                    trim[2] = np.clip(trim[2] + 0.10 * error[2], -0.006, 0.006)
                if c.phase == "set_on_target":
                    c.setdown_trim_z = trim[2]
                return tcp + error + trim

            return target

        wps = [
            FrankaWaypoint("hover_rack", (r_xy[0], r_xy[1], 0.160), r_pick, 0.038, tol=0.006, max_steps=56, speed=0.016, symmetric_jaws=False),
            FrankaWaypoint("descend_rack", (r_xy[0], r_xy[1], HANDLE_REST_Z + GRASP_DZ), r_pick, 0.038, tol=0.0025, dwell=5, max_steps=52, speed=0.0085, symmetric_jaws=False),
            FrankaWaypoint("grasp_handle", (r_xy[0], r_xy[1], HANDLE_REST_Z + GRASP_DZ), r_pick, 0.0022, dwell=18, max_steps=24, speed=0.005, symmetric_jaws=False),
            FrankaWaypoint("lift_spatula", (r_xy[0], r_xy[1], 0.175), r_pick, 0.0022, tol=0.010, max_steps=38, speed=0.011, symmetric_jaws=False),
            FrankaWaypoint("align_plate_entry", (scrape_x, y_entry_handle, 0.128), r_graze_y, 0.0022, tol=0.005, ori_tol=0.06, dwell=5, max_steps=64, speed=0.011, symmetric_jaws=False),
            FrankaWaypoint("acoustic_touchdown", td_pos, r_graze_y, 0.0022, tol=0.003, dwell=1, max_steps=280, speed=0.00082, symmetric_jaws=False),
            FrankaWaypoint("scoop_slide_under", glide_pos, r_graze_y, 0.0022, tol=1e-5, dwell=1, max_steps=410, speed=0.009, symmetric_jaws=False),
            FrankaWaypoint("scoop_clear_rim", clear_rim_pos, r_clear_y, 0.0022, tol=0.006, ori_tol=0.06, max_steps=36, speed=0.0044, symmetric_jaws=False),
            FrankaWaypoint("cradle_and_lift", lift_pos, r_carry_y, 0.0022, tol=0.008, ori_tol=0.06, max_steps=42, speed=0.0050, symmetric_jaws=False),
            FrankaWaypoint("transfer_over_target", place_blade_tip(-0.018, 0.140), r_carry_y, 0.0022, tol=0.007, max_steps=85, speed=0.0052, symmetric_jaws=False),
            # Rotate at carry height so the handle can withdraw over bare
            # table beside the target, clear of the raised source plate.
            FrankaWaypoint("turn_over_target", place_blade_tip(0.0, 0.120, 0.040), r_place, 0.0022, tol=0.007, ori_tol=0.05, dwell=5, max_steps=120, speed=0.005, ori_weight=0.32, symmetric_jaws=False),
            FrankaWaypoint("lower_over_target", place_blade_tip(0.0, 0.045, 0.040), r_place, 0.0022, tol=0.004, ori_tol=0.055, max_steps=65, speed=0.0038, symmetric_jaws=False),
            FrankaWaypoint("set_on_target", place_blade_tip(0.0, PLATE_FLOOR_Z + 0.001, 0.040), r_place, 0.0022, tol=0.001, dwell=18, max_steps=90, speed=0.0028, symmetric_jaws=False),
            FrankaWaypoint("withdraw_blade", place_blade_tip(0.0, PLATE_FLOOR_Z + 0.0010, -0.040, withdraw=True), r_place, 0.0022, tol=0.0003, dwell=24, max_steps=145, speed=0.0040, symmetric_jaws=False),
            FrankaWaypoint("retract_safe", place_blade_tip(0.0, 0.100, -0.052), r_place, 0.0022, tol=0.008, dwell=10, max_steps=65, speed=0.005, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        _, t_xy, _, _, hidden_pad_m = _spec(ctx)
        pp = obj_pos(ctx, "patty")
        dist_tgt = float(np.hypot(pp[0] - t_xy[0], pp[1] - t_xy[1]))
        in_plate_z = 0.003 <= float(pp[2]) <= 0.025
        no_overpress = ctx.peak_scrape_force_n < 14.0
        heard_scrape = ctx.scrape_contact_steps >= 10
        ok = (dist_tgt <= 0.068) and in_plate_z and no_overpress and heard_scrape
        return bool(ok), {
            "hidden_pad_mm": round(hidden_pad_m * 1000.0, 1),
            "patty_target_dist_mm": round(dist_tgt * 1000.0, 2),
            "patty_final_z_m": round(float(pp[2]), 4),
            "scrape_contact_steps": int(ctx.scrape_contact_steps),
            "mean_scrape_force_n": round(float(np.mean(ctx.scrape_forces)) if ctx.scrape_forces else 0.0, 3),
            "peak_scrape_force_n": round(float(ctx.peak_scrape_force_n), 3),
            "latched_touchdown": ctx.latched_handle_z is not None,
        }

    return BenchTaskDef(
        task_id=TASK_ID,
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Thin-Blade Stainless Spatula Acoustic Grazing Scrape & Patty Transfer",
        title_zh="薄刃锅铲贴盘底听声刮擦铲饼",
        duration_s=42.0,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(HIDDEN_PADS_MM),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="scrape",
            prompt="A thin stainless steel spatula blade grazes and scrapes smoothly across a matte stoneware plate to scoop up a wooden disc and set it onto an adjacent plate.",
            mass_kg=0.115,
        ),
        contact_pairs=[
            ("blade_plate", ("ThinSteelSpatula",), ("Aud04SourcePlate",)),
            ("patty_target", ("BeechThinPatty",), ("Aud04TargetPlate",)),
        ],
        camera_eye=(1.08, -0.34, 0.50),
        camera_lookat=(0.46, 0.02, 0.07),
        camera_fov=45.0,
    )
