"""Close a retained black polymer slider on a freely moving canvas pouch."""
from __future__ import annotations

import math
import os

import numpy as np

from .harness import BenchTaskDef, TaskAudioMeta
from .tac06_camera import square_camera
from .tac08_seal import set_seal_compliance
from .tac06_pouch import solids, tooth_strip, zip_station_asset
from .randomization import EpisodeSpec, sample_arm_joint_noise
from .servos import aloha_horizontal, aloha_top_down
from .task_kit import (BimanualWaypoint, BimanualWaypointController, poise_ready_joints, obj_pos, obj_quat_xyzw,
                       quat_rotate_vec, quat_up_z, rigid_cfg, yaw_quat)
from sensetwin.sim.backends.newton_materials import bind_materials
from .tac06_contacts import (normals as _normals, tool as _tool)
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

ORIGIN = np.array([0.43, 0., 0.0003])
STROKE = 0.155
TRACK_CENTER = 0.0035
OPEN_Y = TRACK_CENTER - STROKE/2
Q = yaw_quat(math.pi)
FOOT_Z = 0.0795
TAPE_ANGLE = math.radians(2.25)
LEAVES = ((-1, "tape_a", "ZipTapeA"), (1, "tape_b", "ZipTapeB"))
N_ZIP_STATIONS = 14


def _sample(rng, variant_id, seed):
    return EpisodeSpec(seed=seed, variant_id=variant_id, **square_camera((0.815,-0.105,0.397),(0.427,0.,0.068)),
                       params={"snag_y_frac":rng.uniform(0.35,0.65)},
                       robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", .012))


def _local(c, p):
    q = obj_quat_xyzw(c, "pouch")
    q[:3] *= -1
    return quat_rotate_vec(q, p-obj_pos(c,"pouch"))

def _waypoint(name, left, right, lg, rg, frames, rotations):
    return BimanualWaypoint(name, left, rotations[0], lg, right, rotations[1], rg,
                            dwell=frames, max_steps=frames, speed=0.008, ori_weight=0.55, symmetric_jaws=False)


def _controller(c):
    # Fixed tabletop IK solutions. Apply episode joint jitter before the first frame.
    poise_ready_joints(c, [
        ("robot_left", c.servo.left, (0.240, -0.52, 0.88, 0.0, 0.36, 0.240), 0.028),
        ("robot_right", c.servo.right, (0.61970, -0.00038, 0.38236, 0.0, 1.18881, 2.19050), 0.03),
    ])
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    tactile = mode == "tactile_closed_loop"
    src = obj_pos(c,"pouch")
    rot = obj_quat_xyzw(c,"pouch")
    axis = quat_rotate_vec(rot, (0,1,0))
    up = quat_rotate_vec(rot, (0,0,1))
    l = src + quat_rotate_vec(rot,(0,-0.1235,0.0425))
    r = obj_pos(c,"slider") + 0.024*up
    rotations = [aloha_horizontal("left", pitch=math.radians(34), device=c.device), aloha_top_down("right", yaw=math.pi, device=c.device)]
    work = r.copy()
    width = {"left":0.012, "right":0.0155}
    def grip(side):
        def update(ctx):
            if not tactile:
                return 0.0025 if side=="left" else 0.
            error = (3.5 if side=="left" else 4.6) - max(_normals(ctx,side))
            width[side] = float(np.clip(width[side]-np.clip(0.00025*error,-0.00055,0.00055),
                                        0.,0.043))
            return width[side]
        return update

    history = []
    reverse_start = None
    reverse_ticks = 0
    def pull(ctx):
        nonlocal reverse_start, reverse_ticks
        # Track progress of the visible ring against the visible pouch seam.
        # Pad shear distinguishes a loaded snag from a slow waypoint approach.
        center = obj_pos(ctx,"slider")
        travel = _local(ctx,center)[1]-ctx.open_local[1]
        history.append((travel,ctx.shear))
        if len(history)>6:
            history.pop(0)
        stalled = (len(history)==6 and np.ptp([v for v,_ in history])<.00040
                   and np.mean([v for _,v in history])>1.4 and ctx.holdback>.30)
        if tactile and reverse_start is None and stalled and travel>.012 and travel<STROKE-.005:
            reverse_start = _tool(ctx,"right").copy()
            reverse_ticks = 0
        if reverse_start is not None:
            reverse_ticks += 1
            u = min(1.,reverse_ticks/20.)
            work[:] = reverse_start-u*.0135*axis+u*.0030*up
            if reverse_ticks >= 34:
                reverse_start = None
                history.clear()
        else:
            work[:] += .00087*axis
            ahead = (work-r) @ axis
            bound = min(travel+.0090,STROKE+.0038)
            if ahead>bound:
                work[:] -= (ahead-bound)*axis
            work[2] += np.clip(r[2]-work[2],-.00018,.00018)
        return work

    gl, gr = grip("left"), grip("right")
    def wp(name, lp, rp, lg, rg, frames):
        return _waypoint(name,lp,rp,lg,rg,frames,rotations)
    return BimanualWaypointController([
        wp("approach",l-0.038*axis+0.056*up,r+0.064*up,0.024,0.021,58),
        wp("descend_anchor",l,r+0.064*up,0.022,0.021,42),
        wp("pinch_anchor",l,r+0.058*up,gl,0.021,34),
        wp("descend",l,r,gl,0.020,48),
        wp("pinch",l,r,gl,gr,52),
        wp("pull",l,pull,gl,gr,338),
        wp("release",l,lambda ctx: work,0.024,0.020,18),
        wp("withdraw",l-0.050*axis+0.03*up,lambda ctx: work+0.054*up,0.028,0.024,44),
    ])


def _check(c):
    local = _local(c,obj_pos(c,"slider"))-c.open_local
    progress = float(local[1])
    upright = quat_up_z(obj_quat_xyzw(c,"pouch"))
    disp = float(np.linalg.norm(obj_pos(c,"pouch")-ORIGIN))
    ok = (progress >= STROKE-0.004 and upright>0.90 and disp<0.060
          and abs(local[0]) < 0.004 and abs(local[2])<0.006 and c.cleared and not c.slipped)
    return bool(ok), dict(progress_m=progress, stroke_fraction=progress/STROKE,
                          cross_track_m=local[0], height_error_m=local[2], pouch_up_z=upright,
                          pouch_disp_m=disp,max_disp_m=c.max_disp,max_yaw_deg=c.max_yaw,
                          snag_y_frac=c.snag_fraction,snagged=c.snagged,snag_at_m=c.snag_at,
                          cleared=c.cleared,backstep_m=c.clear_back,lift_m=c.clear_lift,
                          peak_snag_shear_n=c.peak_shear,slipped=c.slipped)


def task_tac_06_bimanual_zipper() -> BenchTaskDef:
    def entities():
        bank = WeldBank([Weld("initial_stiction","CanvasPouch","ZipperSlider",enabled=True),
                         Weld("fold","CanvasPouch","ZipperSlider",enabled=False)] +
                        [Weld(k,"CanvasPouch",name,enabled=True) for _,k,name in LEAVES],1).bind()
        task.weld_bank = bank
        set_seal_compliance(bank,["fold","initial_stiction",*(k for _,k,_ in LEAVES)])
        bind_materials({"*/CanvasPouch/Collision/Canvas*":{"mu":0.55, "priority":1},
                        "*/CanvasPouch/Collision/Tail*":{"mu":0.95},
                        "*/CanvasPouch/Collision/Tape*":{"mu":0.15},
                        "*/CanvasPouch/Collision/Return*":{"mu":0.15},
                        "*/ZipperSlider/Collision/Shoe*":{"mu":0.15},
                        "*/aloha_*_finger_grip_pad_col*":{"mu":0.85,"condim":4}})
        pouch, slider = solids(TRACK_CENTER, OPEN_Y, STROKE, FOOT_Z)
        objects = {key: rigid_cfg(a.root_name,a.export("tac06_"+key),tuple(pos),Q,kinematic=False)
                for key,a,pos in (("pouch",pouch,ORIGIN),("slider",slider,ORIGIN+(0,-OPEN_Y,FOOT_Z)))}
        from sensetwin.sim.upstream import resolve_symbol
        _mgr = resolve_symbol("NewtonManager")[0]
        _evt = resolve_symbol("PhysicsEvent")[0]
        _flg = resolve_symbol("ShapeFlags")[0]
        def _disable_zip_vis_col(payload=None):
            _cb_h.deregister()
            from sensetwin.sim.backends.newton_builder import current_builder
            _b = current_builder()
            for _i, _nm in enumerate(_b.shape_label):
                if "/ZipChain_" in _nm:
                    _b.shape_flags[_i] &= ~int(_flg.COLLIDE_SHAPES | _flg.COLLIDE_PARTICLES)
        _cb_h = _mgr.register_callback(_disable_zip_vis_col, event=_evt.MODEL_INIT)

        for sign, key, name in LEAVES:
            leaf = tooth_strip(sign,STROKE)
            objects[key] = rigid_cfg(name,leaf.export("tac06_"+key),tuple(ORIGIN+(0,-OPEN_Y,FOOT_Z)),
                                     yaw_quat(math.pi-sign*TAPE_ANGLE))
        seg_len = (STROKE + 0.014) / N_ZIP_STATIONS
        for idx in range(N_ZIP_STATIONS):
            for side in (-1, 1):
                st_asset = zip_station_asset(side, idx, seg_len)
                tag = f"zip_{'l' if side < 0 else 'r'}_{idx}"
                objects[tag] = rigid_cfg(st_asset.root_name, st_asset.export(f"tac06_{tag}"), tuple(ORIGIN + (0, 0, FOOT_Z)), Q, kinematic=True)
        return objects

    task = BenchTaskDef(
                        task_id="tac_06_bimanual_zipper",
                        modality="tactile",robot_mode="aloha_bimanual",
                        title_en="Tensioning and closing a canvas pouch",title_zh="双臂张紧与拉链解卡",
                        video_width=640, video_height=640, default_episode_seed=0, duration_s=22.0, build_entities=entities,sample_episode=_sample,
                        controller_factory=_controller,check_success=_check,
                        audio_meta=TaskAudioMeta(material="plastic_hard_2",mechanism="scrape",mass_kg=0.012),
                        contact_pairs=[("jaw_load", ("_finger_grip_pad_col",),
                                        ("/CanvasPouch/", "/ZipperSlider/"))])
    return task
