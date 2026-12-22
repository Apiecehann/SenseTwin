"""Bimanual removal of a screw cap from a salt-filled 200 mL bottle."""
from __future__ import annotations

import math

import numpy as np

from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from .servos import aloha_horizontal, aloha_top_down
from .tac06_camera import square_camera
from .tac06_contacts import normals
from .tac08_bottle import bottle_assets, bottle_lighting, CAP_BOTTOM, PITCH, TURNS
from .tac08_seal import set_seal_compliance
from .task_kit import BimanualWaypoint, BimanualWaypointController, poise_ready_joints, obj_pos, obj_quat_xyzw, quat_up_z, rigid_cfg
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

ORIGIN = np.array([.43, .008, .0004])
PARK = np.array([.020, -.100, 0.])


def _sample(rng, variant_id, seed):
    p = ORIGIN + (*rng.uniform(-.006,.006,2), 0.)
    return EpisodeSpec(seed=seed, variant_id=variant_id,
                       entity_poses={"jar": pose7_from_pos_quat(p),
                                     "cap": pose7_from_pos_quat(p+(0,0,CAP_BOTTOM))},
                       robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", .012),
                       params={"breakaway_nm":float(rng.uniform(.080,.125)),
                               "turns_to_free":float(TURNS)},
                       **square_camera((.789,-.165,.287),(.437,-.024,.086)))


def _controller(c):
    # Fixed tabletop IK solutions. Apply episode joint jitter before the first frame.
    poise_ready_joints(c, [
        ("robot_left", c.servo.left, (0.13654, 0.47116, 0.80072, 1.6757, -1.69433, -0.2984), 0.043),
        ("robot_right", c.servo.right, (0.66829, -0.0179, 0.20168, 0.0, 1.38702, 2.50089), 0.036),
    ])
    p = obj_pos(c,"jar")
    release_angle = math.tau*c.ep_spec.params.get("turns_to_free", 2.1)
    left = p + (0,-.0045,.062)
    # Top-down pad centre lies 4.8 mm above the controller TCP.
    pos = lambda z: p + (0,0,z)
    mouth = None
    tracking_xy = None
    def spin_tcp(ctx):
        nonlocal mouth, tracking_xy
        cap = obj_pos(ctx,"cap")
        if mouth is None:
            mouth = cap.copy()
            tracking_xy = cap[:2].copy()
        # Re-centre from the visible circular rim while the left hand holds
        # the bottle upright. Use the screw lead for the axial trajectory.
        if quat_up_z(obj_quat_xyzw(ctx,"jar"))>math.cos(math.radians(3.)):
            offset = np.clip(cap[:2]-mouth[:2],-.005,.005)
            tracking_xy += np.clip(mouth[:2]+offset-tracking_xy,-.00020,.00020)
        rise = PITCH*np.clip(ctx.cap_angle,0.,release_angle)/math.tau
        return np.array([*tracking_xy,mouth[2]+.0120+rise+(.00035 if ctx.broken else 0.)])
    def above_cap(ctx):
        return spin_tcp(ctx)+(0,0,.028)
    rotation_l = aloha_horizontal("left", pitch=math.radians(-5), device=c.device)
    yaw0, yaw1 = np.deg2rad([165., 261.])

    wps = []
    def wp(name, lp, rp, lg, rg, yaw, ticks):
        rot = aloha_top_down("right",yaw=float(yaw),device=c.device) if not callable(yaw) else yaw
        wps.append(BimanualWaypoint(name,lp,rotation_l,lg,rp,rot,rg,
                                    dwell=ticks,max_steps=ticks,symmetric_jaws=False,
                                    ori_weight=.65,speed=.008))

    lg = .0118
    cap_width = .0173
    def rg(ctx):
        nonlocal cap_width
        measured = np.mean(normals(ctx,"right"))
        cap_width = float(np.clip(cap_width+np.clip((measured-9.0)*.00007,-.00026,.00026),.009,.020))
        return cap_width
    wp("approach",left+(0,.055,.050),pos(.182),.043,.036,yaw0,52)
    wp("level",left+(0,.055,0),pos(.175),.043,.036,yaw0,45)
    feed = [0]
    def body_approach(ctx):
        feed[0] += 1
        u = min(1.,feed[0]/68.)
        s = u*u*(3.-2.*u)
        return left+(0,.055*(1.-s),0.)
    wp("align",body_approach,pos(.175),.043,.036,yaw0,76)
    wp("clamp_body",left,pos(.166),lg,.035,yaw0,28)
    wp("stabilize",left,spin_tcp,lg,.033,yaw0,40)
    wp("pinch",left,spin_tcp,lg,rg,yaw0,42)
    for i in range(10):
        def turn_rotation():
            tick = 0.
            samples = 0
            def rot(ctx):
                nonlocal tick, samples
                samples += 1
                tick += 1. if ctx.broken else min(.9,.10+.024*samples)
                u = min(1.,tick/62.)
                return aloha_top_down("right",yaw=yaw0+(yaw1-yaw0)*u,device=ctx.device)
            return rot
        wp(f"turn{i+1}",left,spin_tcp,lg,rg,turn_rotation(),82)
        def stroke_end():
            rot = None
            def keep(ctx):
                nonlocal rot
                if rot is None:
                    rot = ctx.servo.right.hand_rot()[0].detach().clone()
                return rot
            return keep
        release_rot = stroke_end()
        wp(f"open{i+1}",left,spin_tcp,lg,.034,release_rot,12)
        wp(f"clear{i+1}",left,above_cap,lg,.034,release_rot,15)
        wp(f"rewind{i+1}",left,above_cap,lg,.034,yaw0,30)
        wp(f"lower{i+1}",left,spin_tcp,lg,.034,yaw0,15)
        wp(f"regrip{i+1}",left,spin_tcp,lg,rg,yaw0,18)
    lift_index = len(wps)
    held_rot = [None]
    def hold_orientation(ctx):
        if held_rot[0] is None:
            held_rot[0] = ctx.servo.right.hand_rot()[0].detach().clone()
        return held_rot[0]
    park = p+PARK
    def glide(end, frames):
        start = None
        tick = 0
        def target(ctx):
            nonlocal start, tick
            if start is None:
                start = ctx.servo.right.tool_pos()[0].detach().cpu().numpy().copy()
            tick += 1
            u = min(1.,tick/(frames-8))
            return start+(end-start)*(u**3*(10+u*(-15+6*u)))
        return target

    wp("lift",left,glide(pos(.181),40),lg,rg,hold_orientation,40)
    wp("carry",left,glide(park+(0,0,.135),60),lg,rg,hold_orientation,60)
    wp("place",left,glide(park+(0,0,.0140),76),lg,rg,hold_orientation,76)
    wp("release",left,park+(0,0,.0140),lg,.035,hold_orientation,15)
    wp("unclamp_body",left,park+(0,0,.045),.040,.035,hold_orientation,18)
    wp("withdraw",left+(0,.055,.026),park+(0,0,.052),.040,.035,yaw0,45)

    class CapController(BimanualWaypointController):
        def step(self, context):
            if not context.free and self.idx == lift_index and self.wps[-1].name != "stop":
                # Stroke budget exhausted. Release both parts in place.
                self.wps = self.wps[:lift_index] + [
                    BimanualWaypoint("stop",left,rotation_l,.040,spin_tcp,
                                     context.servo.right.hand_rot()[0].detach().clone(),.036)]
            if context.free and self.idx < lift_index:
                self.idx, self.entered = lift_index, False
            super().step(context)
            if context.phase == "withdraw" and self.phase_steps >= 45:
                goals = (left+(0,.055,.026), park+(0,0,.052))
                arms = (context.servo.left, context.servo.right)
                if all(np.linalg.norm(arm.tool_pos()[0].tolist()-goal) < .004
                       for arm, goal in zip(arms, goals)):
                    if not hasattr(context, "episode_end_step"):
                        context.episode_end_step = context.step_idx + 15
    return CapController(wps)


def _check(c):
    j, cap = obj_pos(c,"jar"), obj_pos(c,"cap")
    drift = float(np.linalg.norm(j-c.base_start))
    park_error = float(np.linalg.norm(cap[:2]-c.base_start[:2]-PARK[:2]))
    up = quat_up_z(obj_quat_xyzw(c,"jar"))
    slip = math.degrees(c.max_clamped_slip)
    ok = (c.broken and c.free and c.lift_clear and not c.lost_grip and slip<16.
          and c.max_radial_error<.002 and c.max_axis_error<.002 and c.max_tilt<7.
          and c.max_flank_load>0. and c.max_body_drift<.016 and up>.98 and park_error<.018 and abs(cap[2])<.005)
    return bool(ok), dict(signed_turns=c.cap_angle/math.tau, turns_required=c.turns_required,
                          max_axis_error_m=c.max_axis_error, max_eccentricity_m=c.max_radial_error,
                          max_engaged_tilt_deg=c.max_tilt, pitch_m=PITCH, peak_thread_flank_n=c.max_flank_load, thread_rise_m=c.max_rise, breakaway_nm=c.break_load, breakaway_target_nm=c.breakaway_target,
                          release_nm=c.exit_load, peak_pad_torque_nm=c.max_torque, body_up_z=up,
                          base_drift_m=drift, max_base_drift_m=c.max_body_drift,
                          seal_broken=c.broken, unthreaded=c.free, lifted=c.lift_clear,
                          lost_grip=c.lost_grip, carry_relative_shift_m=c.carry_shift_m, carry_relative_tilt_deg=c.carry_tilt_deg, max_clamped_slip_deg=slip, park_error_m=park_error,
                          max_left_pinch_n=c.max_left,max_right_pinch_n=c.max_right,cap_z_m=float(cap[2]))


def task_tac_08_bimanual_bottle_cap():
    def entities():
        bank = WeldBank([Weld("screw","SaltBottle","WhiteClosure",enabled=True)],1).bind()
        task.weld_bank = bank
        set_seal_compliance(bank,["screw"],("/SaltBottle/","/WhiteClosure/","_grip_pad_col"),threaded_pair=True)
        bind_materials({"*/aloha_*_finger_grip_pad_col*":{"mu":.95,"priority":3,"condim":4,"mu_torsional":.0008},
                        "*/WhiteClosure/Collision/*":{"mu":.28,"mu_torsional":.0008},
                        "*/SaltBottle/Collision/*":{"mu":.28,"mu_torsional":.0008},
                        "*/SaltBottle/Collision/FilledVolume*":{"mu":.68},
                        "*/SaltBottle/Collision/FlatFoot*":{"mu":.68},
                        "*/SaltBottle/Collision/Male*":{"mu":.22,"priority":2,"condim":3,"ke":90000.,"kd":600.},
                        "*/WhiteClosure/Collision/Female*":{"mu":.22,"priority":2,"condim":3,"ke":90000.,"kd":600.}})
        jar,cap = bottle_assets()
        return {k:rigid_cfg(a.root_name,a.export("tac08_"+k),tuple(p))
                for k,a,p in (("jar",jar,ORIGIN),("cap",cap,ORIGIN+(0,0,CAP_BOTTOM)))}
    task = BenchTaskDef(
                        task_id="tac_08_bimanual_bottle_cap",
                        modality="tactile",robot_mode="aloha_bimanual",
                        title_en="Unscrewing a white cap from a salt-filled 200 mL bottle",
                        title_zh="双臂旋开盐填充白瓶",duration_s=74.0,video_width=640,video_height=640,
                        default_episode_seed=0,build_entities=entities,sample_episode=_sample,
                        controller_factory=_controller,check_success=_check,
                        post_scene_hook=bottle_lighting,
                        audio_meta=TaskAudioMeta(material="plastic_hard_2",mechanism="scrape",mass_kg=.0045),
                        contact_pairs=[("right_grasp",("_finger_grip_pad_col",),("/WhiteClosure/",)),
                                       ("cap_table",("/WhiteClosure/",),("/Table",))])
    return task
