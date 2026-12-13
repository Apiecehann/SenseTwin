"""D08 (`3d_08_bimanual_hang_frame`): Bimanual hanging of a glassless A4 solid-wood frame
with dual rear brass sawtooth hangers onto variable-depth dual M5 thumbscrew pegs on a blue scissor jack."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from .d06_control import array, command, hand, light_workcell, pose, recalibrate, tcp
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import ASSET_OUT_DIR, MeshAsset, bind_pbr_material
from .randomization import EpisodeSpec, pose7_from_pos_quat, pose7_from_xyzyaw, rot2d_xy, sample_arm_joint_noise
from .servos import aloha_horizontal, aloha_top_down, rot_euler
from .sim26_common import add_vis_cylinder, make_blue_scissor_jack_usd, sim26_rigid_cfg
from .task_kit import BimanualWaypoint, BimanualWaypointController, euler_quat, obj_pos, obj_quat_xyzw, poise_ready_joints

TASK_ID = "3d_08_bimanual_hang_frame"

# (jack_height_mm, peg_len_mm) across 3 geometry variants (matching spec 6-15 mm exposed peg depth!)
VARIANTS: tuple[tuple[float, float], ...] = (
    (72.0, 11.0),
    (88.0, 8.0),
    (104.0, 14.0),
)

PEG_HALF_SPAN_Y = 0.076   # 152 mm spacing between left & right M5 pegs / sawtooth hangers
PEG_Z_ON_BOARD = 0.160    # Peg height above top deck of blue scissor jack
FRAME_HALF_W = 0.142      # 284 mm (~30 cm) A4 landscape frame width along Y (stiles at +/-133 mm sit outside 212 mm pegboard!)
FRAME_HALF_H = 0.084      # 168 mm frame height along X when flat
FRAME_DEPTH = 0.026       # 26 mm solid-wood gallery frame depth (17 mm rear peg pocket + art card + front rabbet)
STILE_W = 0.018           # 18 mm solid wood border width (pinched along +/-Y by both parallel grippers!)
GRASP_STILE_Y = FRAME_HALF_W - 0.5 * STILE_W  # 0.133 m
REST_PAD_H = 0.008        # 8 mm thin felt mat under flat frame


def _pine_texture() -> Path:
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_OUT_DIR / "d08_pine_wood_1k.png"
    if path.is_file():
        return path
    rng = np.random.default_rng(3081)
    n = 512
    y, x = np.mgrid[0:1:complex(n), 0:1:complex(n)]
    grain = gaussian_filter(rng.standard_normal((n, n)), (2.2, 26.0))
    grain = (grain - grain.mean()) / (grain.std() + 1e-8)
    rings = np.sin(2.0 * np.pi * (9.5 * y + 0.16 * gaussian_filter(rng.standard_normal((n, n)), 18.0)))
    base = np.array([214.0, 182.0, 138.0])[None, None, :]
    rgb = base + 11.0 * rings[..., None] + 7.5 * grain[..., None]
    tmp = path.with_suffix(f".{os.getpid()}.png")
    Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(tmp)
    os.replace(tmp, path)
    return path


def _art_print_texture() -> Path:
    """Matte museum art card (zero glass, zero text) with warm off-white mat and geometric mountain motif."""
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_OUT_DIR / "d08_matte_art_card.png"
    if path.is_file():
        return path
    w, h = 640, 460
    rng = np.random.default_rng(3082)
    paper = np.full((h, w, 3), (236.0, 231.0, 221.0), dtype=np.float64)
    paper += 2.8 * gaussian_filter(rng.standard_normal((h, w, 3)), (1.1, 1.1, 0.0))
    img = Image.fromarray(np.uint8(np.clip(paper, 0, 255)))
    dr = ImageDraw.Draw(img)
    # Inner recessed art window inside cream mat border
    mx, my = 68, 54
    dr.rectangle((mx, my, w - mx, h - my), fill=(225, 217, 203), outline=(186, 176, 160), width=2)
    # Warm muted sun circle
    dr.ellipse((w // 2 - 48, my + 42, w // 2 + 48, my + 138), fill=(204, 132, 96))
    # Layered minimalist sage & slate hills
    dr.polygon([(mx + 2, h - my - 2), (mx + 145, my + 150), (mx + 320, h - my - 2)], fill=(122, 143, 128))
    dr.polygon([(mx + 170, h - my - 2), (w - mx - 135, my + 128), (w - mx - 2, h - my - 2)], fill=(86, 104, 108))
    dr.rectangle((mx, h - my - 28, w - mx, h - my), fill=(168, 152, 130))
    tmp = path.with_suffix(f".{os.getpid()}.png")
    img.save(tmp)
    os.replace(tmp, path)
    return path


_D08_ASSET_CACHE: dict[int, tuple[str, str, str, str]] = {}


def _make_d08_assets(variant_id: int) -> tuple[str, str, str, str]:
    vid = int(variant_id) % len(VARIANTS)
    if vid in _D08_ASSET_CACHE:
        return _D08_ASSET_CACHE[vid]

    h_mm, peg_mm = VARIANTS[vid]
    L_peg = peg_mm / 1000.0
    jack_usd = make_blue_scissor_jack_usd(height_mm=h_mm, tilt_deg=0.0)
    pine_tex = _pine_texture()
    art_tex = _art_print_texture()

    # 1. Vertical matte pine pegboard (212 mm wide so +/-133 mm outer frame stiles & grippers clear board sides completely!)
    pb = MeshAsset(f"PinePegBoard_v{vid}", kinematic=True)
    m_pine = bind_pbr_material(pb.stage, f"{pb.mat_root}/Pine", (0.72, 0.56, 0.38), texture_file=pine_tex, roughness=0.74)
    m_brkt = pb.mat("steel_l_bracket", (0.64, 0.67, 0.70), roughness=0.34, metallic=0.84)
    m_brass = pb.mat("knurled_brass_peg", (0.78, 0.63, 0.31), roughness=0.36, metallic=0.86)
    m_thread = pb.mat("m5_steel_shaft", (0.72, 0.74, 0.77), roughness=0.32, metallic=0.88)

    board_w, board_h, board_t = 0.212, 0.198, 0.016
    pb.add_beveled_box("pine_panel", (board_t * 0.5, 0.0, 0.004 + board_h * 0.5), (board_t, board_w, board_h), m_pine, bevel=0.002)
    pb.add_col_box("col_panel", (board_t * 0.5, 0.0, 0.004 + board_h * 0.5), (board_t, board_w, board_h))

    for sy in (-0.052, +0.052):
        tag = "l" if sy > 0 else "r"
        pb.add_beveled_box(f"l_foot_{tag}", (0.024, sy, 0.0025), (0.048, 0.020, 0.0045), m_brkt, bevel=0.0008)
        pb.add_beveled_box(f"l_upright_{tag}", (board_t + 0.0025, sy, 0.032), (0.0045, 0.020, 0.058), m_brkt, bevel=0.0008)

    # Twin M5 knurled thumbscrew pegs at Y = +/- PEG_HALF_SPAN_Y, Z = PEG_Z_ON_BOARD, protruding toward -X by L_peg
    for sy, tag in ((-PEG_HALF_SPAN_Y, "right"), (+PEG_HALF_SPAN_Y, "left")):
        add_vis_cylinder(pb, f"insert_{tag}", (-0.0008, sy, PEG_Z_ON_BOARD), 0.0045, 0.002, m_brass, euler_deg=(0.0, 90.0, 0.0))
        add_vis_cylinder(pb, f"shaft_{tag}", (-0.5 * L_peg, sy, PEG_Z_ON_BOARD), 0.0024, L_peg, m_thread, euler_deg=(0.0, 90.0, 0.0))
        pb.add_col_box(f"col_shaft_{tag}", (-0.5 * L_peg, sy, PEG_Z_ON_BOARD), (L_peg, 0.0044, 0.0044))
        add_vis_cylinder(pb, f"cap_{tag}", (-L_peg - 0.0014, sy, PEG_Z_ON_BOARD), 0.0042, 0.0028, m_brass, bevel=0.0006, euler_deg=(0.0, 90.0, 0.0))
        pb.add_col_box(f"col_cap_{tag}", (-L_peg - 0.0014, sy, PEG_Z_ON_BOARD), (0.0028, 0.0078, 0.0078))

    board_usd = pb.export(f"d08_pine_pegboard_v3_{vid}")

    # 2. Glassless A4 landscape matte solid-wood frame (20 mm thick) + recessed matte art print + dual rear brass sawtooth hangers
    fr = MeshAsset("GlasslessWoodFrame", mass_kg=0.092)
    fr.set_friction(2.10, 1.90, 0.42)
    m_wood = bind_pbr_material(fr.stage, f"{fr.mat_root}/WalnutOak", (0.54, 0.39, 0.25), texture_file=pine_tex, roughness=0.68)
    m_art = bind_pbr_material(fr.stage, f"{fr.mat_root}/ArtCard", (0.90, 0.88, 0.84), texture_file=art_tex, roughness=0.86)
    m_kraft = fr.mat("kraft_backing", (0.48, 0.38, 0.27), roughness=0.84)
    m_saw = fr.mat("sawtooth_brass", (0.80, 0.65, 0.30), roughness=0.35, metallic=0.88)

    rail_len_y = 2.0 * FRAME_HALF_W
    stile_len_x = 2.0 * (FRAME_HALF_H - STILE_W)
    z_mid = 0.5 * FRAME_DEPTH
    x_rail = FRAME_HALF_H - 0.5 * STILE_W
    stile_y = FRAME_HALF_W - 0.5 * STILE_W
    # Top rail (+X_local): recess rear collider to Z in [0.018, 0.026] so 18 mm rear peg pocket extends behind top rail!
    fr.add_beveled_box("top_rail", (+x_rail, 0.0, z_mid), (STILE_W, rail_len_y, FRAME_DEPTH), m_wood, bevel=0.0014)
    fr.add_col_box("col_top_rail", (+x_rail, 0.0, 0.022), (STILE_W, rail_len_y, 0.008))
    fr.add_beveled_box("bot_rail", (-x_rail, 0.0, z_mid), (STILE_W, rail_len_y, FRAME_DEPTH), m_wood, bevel=0.0014)
    fr.add_col_box("col_bot_rail", (-x_rail, 0.0, z_mid), (STILE_W, rail_len_y, FRAME_DEPTH))

    # Left stile (+Y_local) & right stile (-Y_local) — grasped vertically from above across 18 mm Y-width, then pitched 90 deg upright!
    fr.add_beveled_box("left_stile", (0.0, +stile_y, z_mid), (stile_len_x, STILE_W, FRAME_DEPTH), m_wood, bevel=0.0014)
    fr.add_col_box("col_left_stile", (0.0, +stile_y, z_mid), (stile_len_x, STILE_W, FRAME_DEPTH))
    fr.add_beveled_box("right_stile", (0.0, -stile_y, z_mid), (stile_len_x, STILE_W, FRAME_DEPTH), m_wood, bevel=0.0014)
    fr.add_col_box("col_right_stile", (0.0, -stile_y, z_mid), (stile_len_x, STILE_W, FRAME_DEPTH))

    # Recessed glassless matte art print + kraft backing board at Z_local in [0.0175, 0.0200] (center collider leaves +/-27 mm finger clearance inside stiles!)
    win_x = 2.0 * (FRAME_HALF_H - STILE_W) + 0.004
    win_y = 2.0 * (FRAME_HALF_W - STILE_W) + 0.004
    fr.add_beveled_box("kraft_back", (0.0, 0.0, 0.0182), (win_x, win_y, 0.0012), m_kraft, bevel=0.0004)
    fr.add_beveled_box("matte_art", (0.0, 0.0, 0.0193), (win_x, win_y, 0.0011), m_art, bevel=0.0003)
    fr.add_col_box("col_art_board", (0.0, 0.0, 0.0187), (win_x - 0.016, win_y - 0.074, 0.0022))

    # Dual rear brass sawtooth picture hangers across inner bottom edge of top rail:
    HOOK_X_LOCAL = FRAME_HALF_H - STILE_W - 0.0022  # +0.0638 m
    for sy, tag in ((-PEG_HALF_SPAN_Y, "right"), (+PEG_HALF_SPAN_Y, "left")):
        fr.add_beveled_box(f"saw_bar_{tag}", (HOOK_X_LOCAL, sy, 0.0028), (0.0042, 0.028, 0.0048), m_saw, bevel=0.0006)
        fr.add_col_box(f"col_saw_bar_{tag}", (HOOK_X_LOCAL, sy, 0.0028), (0.0042, 0.026, 0.0048))
        for cy_off, ctag in ((-0.010, "a"), (+0.010, "b")):
            fr.add_beveled_box(f"saw_cheek_{tag}_{ctag}", (HOOK_X_LOCAL - 0.0055, sy + cy_off, 0.0028), (0.0075, 0.0045, 0.0048), m_saw, bevel=0.0005)
            fr.add_col_box(f"col_saw_cheek_{tag}_{ctag}", (HOOK_X_LOCAL - 0.0055, sy + cy_off, 0.0028), (0.0075, 0.0045, 0.0048))

    frame_usd = fr.export(f"d08_glassless_frame_v7_{vid}")

    # 3. Thin matte charcoal felt desktop pad under flat frame
    rs = MeshAsset("FrameFeltRest", kinematic=True)
    m_felt = rs.mat("charcoal_felt", (0.16, 0.17, 0.19), roughness=0.88)
    for sy_r, rtag in ((-0.068, "r"), (+0.068, "l")):
        rs.add_beveled_box(f"rest_bar_{rtag}", (0.0, sy_r, 0.5 * REST_PAD_H), (0.136, 0.022, REST_PAD_H), m_felt, bevel=0.0015)
        rs.add_col_box(f"col_rest_{rtag}", (0.0, sy_r, 0.5 * REST_PAD_H), (0.136, 0.022, REST_PAD_H))
    rest_usd = rs.export("d08_frame_felt_rest_v2")

    _D08_ASSET_CACHE[vid] = (jack_usd, board_usd, frame_usd, rest_usd)
    return _D08_ASSET_CACHE[vid]


def task_3d_08_bimanual_hang_frame() -> BenchTaskDef:
    def_jack = (0.495, 0.0, 0.0)
    def_frame = (0.325, 0.0, 0.0)
    HOOK_X_LOCAL = FRAME_HALF_H - STILE_W - 0.0022  # +0.0638 m

    def entities_variant(vid: int = 0):
        h_mm, _ = VARIANTS[int(vid) % len(VARIANTS)]
        jack_usd, board_usd, frame_usd, rest_usd = _make_d08_assets(vid)
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id=TASK_ID, slot="jack", kinematic=True),
            "pegboard": sim26_rigid_cfg("PinePegBoard", board_usd, (def_jack[0], def_jack[1], h_mm / 1000.0), task_id=TASK_ID, slot="pegboard", kinematic=True),
            "frame_rest": sim26_rigid_cfg("FrameFeltRest", rest_usd, def_frame, kinematic=True),
            "frame": sim26_rigid_cfg("GlasslessWoodFrame", frame_usd, (def_frame[0], def_frame[1], REST_PAD_H + 0.0002), task_id=TASK_ID, slot="frame", linear_damping=1.4, angular_damping=2.0),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, peg_mm = VARIANTS[vid]
        jx = def_jack[0] + float(rng.uniform(-0.008, 0.008))
        jy = def_jack[1] + float(rng.uniform(-0.014, 0.014))
        jyaw = float(rng.uniform(-0.08, 0.08))
        fx = def_frame[0] + float(rng.uniform(-0.008, 0.008))
        fy = def_frame[1] + float(rng.uniform(-0.014, 0.014))
        fyaw = float(rng.uniform(-0.08, 0.08))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "pegboard": pose7_from_xyzyaw(jx, jy, h_mm / 1000.0, jyaw),
                "frame_rest": pose7_from_xyzyaw(fx, fy, 0.0, fyaw),
                "frame": pose7_from_xyzyaw(fx, fy, REST_PAD_H + 0.0002, fyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.012),
            params={
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw": round(jyaw, 5),
                "jack_h_m": round(h_mm / 1000.0, 4),
                "peg_len_m": round(peg_mm / 1000.0, 4),
                "frame_xy": [round(fx, 5), round(fy, 5)],
                "frame_yaw": round(fyaw, 5),
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            return (
                np.array([float(p["jack_xy"][0]), float(p["jack_xy"][1]), float(p["jack_h_m"])], dtype=np.float64),
                float(p["jack_yaw"]),
                float(p["peg_len_m"]),
                np.array([float(p["frame_xy"][0]), float(p["frame_xy"][1]), 0.0], dtype=np.float64),
                float(p["frame_yaw"]),
            )
        h_mm, peg_mm = VARIANTS[0]
        return (
            np.array([def_jack[0], def_jack[1], h_mm / 1000.0], dtype=np.float64),
            0.0,
            peg_mm / 1000.0,
            np.array([def_frame[0], def_frame[1], 0.0], dtype=np.float64),
            0.0,
        )

    def factory(ctx):
        for arm in (ctx.servo.left, ctx.servo.right):
            recalibrate(arm)
        # Retracted top-down Dorsal-Up ready posture (`q5 = 0.0`, Z ~ 0.19 m -> 0 ready_robot_prop_contacts!)
        poise_ready_joints(ctx, [
            ("robot_left", ctx.servo.left, (-0.340, -0.260, 0.620, 0.0, 1.150, 0.0), 0.036),
            ("robot_right", ctx.servo.right, (0.340, -0.260, 0.620, 0.0, 1.150, 0.0), 0.036),
        ])

        board_origin, jyaw, peg_len, frame_init, fyaw = _spec(ctx)
        rb_z = Rotation.from_euler("z", jyaw)
        rf_z = Rotation.from_euler("z", fyaw)

        # Grasp middle of Left & Right stiles (`x_local = 0.0, y_local = +/-0.133`) from above with `q5 = 0.0`:
        # - At pick (`ry = +pi/2`): hand +X points DOWN (-Z_world), jaws close along +/-Y_frame (pinching 18 mm stiles!), hand +Z points +X_world!
        # - At upright hang (`ry = +0.03`): hand +X points FORWARD (+X_board), jaws STILL close along +/-Y_board, hand +Z points +Z_world (100% Dorsal-Up, q5=0)!
        # - Radial yaw hint `+/-0.26 rad` aligns target_rot with each 6-DoF arm's shoulder-to-stile plane so position IK has ZERO orientation conflict!
        GRASP_Z_LOCAL = 0.0175  # 17.5 mm above frame rear face -> Z_world = 0.008 + 0.0175 = 0.0255 m on table!
        GRASP_Z_FLAT = REST_PAD_H + GRASP_Z_LOCAL
        HOOK_Z_LOCAL = 0.0028

        def flat_stile(side_sign: float, z_w: float) -> np.ndarray:
            off = rf_z.apply([0.0, side_sign * GRASP_STILE_Y, 0.0])
            return np.array([frame_init[0] + off[0], frame_init[1] + off[1], z_w], dtype=np.float64)

        def rot_stile(side: str, theta_yaw: float, ry_down: float):
            # When horizontal (`ry_down -> 0`), align approach yaw slightly inward (`-/+0.24 rad`) along shoulder-to-stile ray!
            horiz_frac = max(0.0, math.cos(ry_down))
            ray_yaw = (-0.24 if side == "left" else +0.24) * horiz_frac
            return rot_euler(0.0, ry_down, theta_yaw + ray_yaw, device=ctx.device)

        rl_pick = rot_stile("left", fyaw, 0.50 * math.pi)
        rr_pick = rot_stile("right", fyaw, 0.50 * math.pi)
        rl_mid = rot_stile("left", 0.5 * (fyaw + jyaw), 0.24 * math.pi)
        rr_mid = rot_stile("right", 0.5 * (fyaw + jyaw), 0.24 * math.pi)
        rl_hang = rot_stile("left", jyaw, 0.02 * math.pi)
        rr_hang = rot_stile("right", jyaw, 0.02 * math.pi)

        # Under `Ry(-pi/2)` from flat (`ry_down: +pi/2 -> 0`):
        # TCP midpoint `(0, 0, GRASP_Z_LOCAL)` to sawtooth midpoint `(HOOK_X_LOCAL, 0, HOOK_Z_LOCAL)`
        # `[HOOK_X_LOCAL, 0, HOOK_Z_LOCAL - GRASP_Z_LOCAL]` -> `[GRASP_Z_LOCAL - HOOK_Z_LOCAL, 0, HOOK_X_LOCAL]`!
        v_hook_from_tcp_board = np.array([
            GRASP_Z_LOCAL - HOOK_Z_LOCAL,      # +0.0147 m
            0.0,
            HOOK_X_LOCAL,                      # +0.0638 m
        ], dtype=np.float64)
        hook_x_in_board = -0.52 * peg_len

        def hang_tcp_nominal(side_sign: float, dx_board: float, dz_peg: float, dy_out: float = 0.0) -> np.ndarray:
            tcp_in_board = np.array([
                (hook_x_in_board + dx_board) - v_hook_from_tcp_board[0],
                side_sign * (GRASP_STILE_Y + dy_out),
                (PEG_Z_ON_BOARD + dz_peg) - v_hook_from_tcp_board[2],
            ], dtype=np.float64)
            return board_origin + rb_z.apply(tcp_in_board)

        def hang_tcp_trimmed(side_sign: float, dx_board: float, dz_peg: float):
            nom = hang_tcp_nominal(side_sign, dx_board, dz_peg)
            nom_v_w = rb_z.apply(v_hook_from_tcp_board)

            def _fn(c):
                fp = obj_pos(c, "frame")
                rf_cur = Rotation.from_quat(obj_quat_xyzw(c, "frame"))
                hook_mid_w = fp + rf_cur.apply([HOOK_X_LOCAL, 0.0, HOOK_Z_LOCAL])
                tcp_mid_w = 0.5 * (tcp(c.servo.left) + tcp(c.servo.right))
                act_v_w = hook_mid_w - tcp_mid_w
                if float(np.linalg.norm(act_v_w - nom_v_w)) < 0.045:
                    corr_b = rb_z.inv().apply(nom_v_w - act_v_w)
                    corr_b[1] = 0.0
                    corr_b = np.clip(corr_b, -0.016, 0.016)
                    return nom + rb_z.apply(corr_b)
                return nom

            return _fn

        g_open = 0.036
        g_pinch = 0.0020    # firm parallel squeeze on 18 mm solid-wood stiles
        g_release = 0.0175  # 35 mm opening -> 8.5 mm air gap on BOTH inner & outer faces of 18 mm stile!

        ctx.hang_settled_steps = 0
        ctx.released_step = None
        ctx.rel_tcp_l = None
        ctx.rel_tcp_r = None

        def on_post(c):
            fp = obj_pos(c, "frame")
            if bool(getattr(c, "scripted", True)):
                if c.released_step is not None and float(fp[2]) > board_origin[2] + 0.060:
                    c.hang_settled_steps += 1
            else:
                lt = tcp(c.servo.left)
                rt = tcp(c.servo.right)
                hands_clear = (np.linalg.norm(lt - fp) > 0.095) and (np.linalg.norm(rt - fp) > 0.095)
                if hands_clear and float(fp[2]) > board_origin[2] + 0.060:
                    c.hang_settled_steps += 1
                else:
                    c.hang_settled_steps = 0

        ctx.on_post_physics = on_post

        def mark_seated(c):
            c.rel_tcp_l = tcp(c.servo.left).copy()
            c.rel_tcp_r = tcp(c.servo.right).copy()
            c.released_step = int(c.step_idx)
            c.emit(0.014, "dual_sawtooth_seated_on_pegs")

        def latch_release_pose(c):
            c.rel_tcp_l = tcp(c.servo.left).copy()
            c.rel_tcp_r = tcp(c.servo.right).copy()

        back_vec = rb_z.apply([-0.115, 0.0, 0.0])

        wps = [
            BimanualWaypoint("hover_stiles", flat_stile(+1.0, 0.130), rl_pick, g_open, flat_stile(-1.0, 0.130), rr_pick, g_open, tol=0.007, ori_tol=0.12, ori_weight=0.18, max_steps=55, speed=0.012, symmetric_jaws=False),
            BimanualWaypoint("descend_stiles", flat_stile(+1.0, GRASP_Z_FLAT), rl_pick, g_open, flat_stile(-1.0, GRASP_Z_FLAT), rr_pick, g_open, tol=0.0035, ori_tol=0.12, ori_weight=0.16, dwell=6, max_steps=52, speed=0.0075, symmetric_jaws=False),
            BimanualWaypoint("grasp_frame", flat_stile(+1.0, GRASP_Z_FLAT), rl_pick, g_pinch, flat_stile(-1.0, GRASP_Z_FLAT), rr_pick, g_pinch, ori_weight=0.16, dwell=22, max_steps=30, speed=0.005, symmetric_jaws=False),
            BimanualWaypoint("lift_and_tilt", flat_stile(+1.0, 0.165), rl_mid, g_pinch, flat_stile(-1.0, 0.165), rr_mid, g_pinch, tol=0.008, ori_tol=0.18, ori_weight=0.16, max_steps=48, speed=0.009, symmetric_jaws=False),
            BimanualWaypoint("flip_upright", hang_tcp_nominal(+1.0, -0.050, +0.016), rl_hang, g_pinch, hang_tcp_nominal(-1.0, -0.050, +0.016), rr_hang, g_pinch, tol=0.006, ori_tol=0.22, ori_weight=0.15, dwell=6, max_steps=56, speed=0.008, symmetric_jaws=False),
            BimanualWaypoint("align_above_pegs", hang_tcp_trimmed(+1.0, -0.024, +0.014), rl_hang, g_pinch, hang_tcp_trimmed(-1.0, -0.024, +0.014), rr_hang, g_pinch, tol=0.004, ori_tol=0.22, ori_weight=0.15, dwell=6, max_steps=44, speed=0.007, symmetric_jaws=False),
            BimanualWaypoint("advance_over_caps", hang_tcp_trimmed(+1.0, +0.0008, +0.014), rl_hang, g_pinch, hang_tcp_trimmed(-1.0, +0.0008, +0.014), rr_hang, g_pinch, tol=0.003, ori_tol=0.22, ori_weight=0.15, dwell=8, max_steps=48, speed=0.0055, symmetric_jaws=False),
            BimanualWaypoint("drop_onto_pegs", hang_tcp_trimmed(+1.0, +0.0012, +0.0044), rl_hang, g_pinch, hang_tcp_trimmed(-1.0, +0.0012, +0.0044), rr_hang, g_pinch, tol=0.003, ori_tol=0.22, ori_weight=0.15, dwell=16, max_steps=46, speed=0.0045, symmetric_jaws=False, on_exit=mark_seated),
            BimanualWaypoint("release_stiles", lambda c: c.rel_tcp_l, rl_hang, g_release, lambda c: c.rel_tcp_r, rr_hang, g_release, ori_weight=0.15, dwell=14, max_steps=20, speed=0.005, symmetric_jaws=False, on_exit=latch_release_pose),
            # Withdraw purely straight backward (-X_board) from latched release pose with zero Y/Z disturbance!
            BimanualWaypoint("retract_clear", lambda c: c.rel_tcp_l + back_vec, rl_hang, g_release, lambda c: c.rel_tcp_r + back_vec, rr_hang, g_release, tol=0.010, ori_tol=0.25, ori_weight=0.15, dwell=36, max_steps=68, speed=0.009, symmetric_jaws=False),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        board_origin, jyaw, peg_len, _, _ = _spec(ctx)
        fp = obj_pos(ctx, "frame")
        fq = obj_quat_xyzw(ctx, "frame")
        rf = Rotation.from_quat(fq)
        rb_inv = Rotation.from_euler("z", -jyaw)

        rel_p = rb_inv.apply(fp - board_origin)
        up_axis = rf.apply([1.0, 0.0, 0.0])
        side_axis = rb_inv.apply(rf.apply([0.0, 1.0, 0.0]))
        roll_deg = abs(math.degrees(math.atan2(float(side_axis[2]), float(side_axis[1]))))
        upright_cos = float(up_axis[2])

        expected_hang_z = (PEG_Z_ON_BOARD + 0.0025) - (HOOK_X_LOCAL - 0.0021)
        z_err_mm = abs(float(rel_p[2]) - expected_hang_z) * 1000.0
        y_err_mm = abs(float(rel_p[1])) * 1000.0
        on_pegs_x = (-peg_len - 0.015) <= float(rel_p[0]) <= 0.008

        lt = tcp(ctx.servo.left)
        rt = tcp(ctx.servo.right)
        hands_clear = (np.linalg.norm(lt - fp) > 0.095) and (np.linalg.norm(rt - fp) > 0.095)

        ok = (
            on_pegs_x
            and (z_err_mm < 18.0)
            and (y_err_mm < 18.0)
            and (upright_cos > 0.95)
            and (roll_deg <= 5.0)
            and hands_clear
            and (ctx.hang_settled_steps >= 30)
        )
        return bool(ok), {
            "frame_rel_board_xyz_m": [round(float(v), 4) for v in rel_p],
            "peg_len_mm": round(peg_len * 1000.0, 1),
            "board_height_mm": round(float(board_origin[2]) * 1000.0, 1),
            "roll_deg": round(roll_deg, 2),
            "upright_cos": round(upright_cos, 4),
            "z_err_mm": round(z_err_mm, 2),
            "y_err_mm": round(y_err_mm, 2),
            "hands_clear": bool(hands_clear),
            "free_hang_frames": int(ctx.hang_settled_steps),
        }

    return BenchTaskDef(
        task_id=TASK_ID,
        modality="3d",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Hanging of Glassless A4 Wood Frame on Variable-Depth Dual Pegs",
        title_zh="双臂将去玻璃 A4 相框背面双锯齿挂钩同步挂上变深双挂钉",
        duration_s=15.5,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        post_scene_hook=light_workcell,
        audio_meta=TaskAudioMeta(
            material="wood_hard_2",
            mechanism="impact",
            prompt="Two robotic arms lift a matte wooden picture frame upright and hang its dual brass sawtooth brackets onto two metal pegs.",
            mass_kg=0.220,
        ),
        contact_pairs=[("frame_pegs", ("GlasslessWoodFrame",), ("PinePegBoard",))],
        camera_eye=(0.25, -0.63, 0.49),
        camera_lookat=(0.45, 0.00, 0.17),
        camera_fov=48.0,
    )
