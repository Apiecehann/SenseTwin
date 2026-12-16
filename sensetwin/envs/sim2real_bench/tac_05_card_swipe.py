"""Mechanical swipe of a blank NFC215 PVC card in the Ruizheyitong USB reader."""
from __future__ import annotations

import math

import numpy as np

from sensetwin.sim.backends.newton_materials import bind_materials
from .harness import BenchTaskDef, TaskAudioMeta
from .tac05_reader_geometry import assets, SLOT_X, GAP, FLOOR
from .randomization import EpisodeSpec, pose7_from_xyzyaw, rot2d_xy, sample_arm_joint_noise, transform_local_pt
from .servos import rot_euler, top_down_franka
from .sim26_common import sim26_rigid_cfg
from .task_kit import FrankaWaypoint, FrankaWaypointController, poise_ready, obj_pos, obj_quat_xyzw, quat_rotate_vec


class SwipeWaypoints(FrankaWaypointController):
    def step(self, ctx):
        if self.wps[self.idx].name == "retry_hover" and ctx.lifted:
            self.idx = next(i for i, point in enumerate(self.wps) if point.name == "align")
            self.entered = False
        super().step(ctx)


def task_tac_05_card_swipe() -> BenchTaskDef:
    def_reader = (0.51, 0.03, 0.0)
    def_holder = (0.433, -0.164, 0.0)
    def_card_z = 0.03705

    def entities():
        # Sliding PVC on the polished head has lower friction than a gripper pad.
        bind_materials({"*/RuizheyitongReader/Collision/ReadHead*": {"priority":1,"condim":3,"mu":.19},
                        "*/RuizheyitongReader/Collision/Guide*": {"priority":1,"condim":3,"mu":.26}})
        reader_usd, holder_usd, card_usd = assets()
        return {
            "reader": sim26_rigid_cfg("RuizheyitongReader", reader_usd, def_reader, task_id="tac_05_card_swipe", slot="reader", kinematic=True),
            "holder": sim26_rigid_cfg("CardStand", holder_usd, def_holder, task_id="tac_05_card_swipe", slot="holder", kinematic=True),
            "card": sim26_rigid_cfg("WhitePVC", card_usd, (def_holder[0], def_holder[1], def_card_z), task_id="tac_05_card_swipe", slot="card", anchor="center"),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        px = def_reader[0] + float(rng.uniform(-0.025, 0.025))
        py = def_reader[1] + float(rng.uniform(-0.022, 0.022))
        pyaw = math.radians(float(rng.uniform(-15.0, 15.0)))
        hx = def_holder[0] + float(rng.uniform(-0.022, 0.022))
        hy = def_holder[1] + float(rng.uniform(-0.018, 0.018))
        hyaw = math.radians(float(rng.uniform(-12.0, 12.0)))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "reader": pose7_from_xyzyaw(px, py, 0.0, pyaw),
                "holder": pose7_from_xyzyaw(hx, hy, 0.0, hyaw),
                "card": pose7_from_xyzyaw(hx, hy, def_card_z, hyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "reader_xy": [round(px, 5), round(py, 5)],
                "reader_yaw_deg": round(math.degrees(pyaw), 3),
                "holder_xy": [round(hx, 5), round(hy, 5)],
                "holder_yaw_deg": round(math.degrees(hyaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "reader_xy" in spec.params:
            px, py = float(spec.params["reader_xy"][0]), float(spec.params["reader_xy"][1])
            pyaw = math.radians(float(spec.params.get("reader_yaw_deg", 0.0)))
            hx, hy = float(spec.params["holder_xy"][0]), float(spec.params["holder_xy"][1])
            hyaw = math.radians(float(spec.params.get("holder_yaw_deg", 0.0)))
        else:
            px, py, pyaw = def_reader[0], def_reader[1], 0.0
            hx, hy, hyaw = def_holder[0], def_holder[1], 0.0
        return (px, py, 0.0), pyaw, (hx, hy, 0.0), hyaw

    def factory(ctx):
        poise_ready(ctx, [(ctx.servo, (0.43, -0.11, 0.150),
                           top_down_franka(math.pi/2, device=ctx.device), .039)],
                    franka_joint_noise=True)
        reader, yaw, holder, holder_yaw = _spec_params(ctx)
        pick_rot=top_down_franka(math.pi/2+holder_yaw,device=ctx.device)
        pick=obj_pos(ctx,"card")+(0,0,.020)
        aligned=top_down_franka(math.pi/2+yaw,device=ctx.device)
        trim=0.
        register=0.
        levelling=np.zeros(2)
        ctx.entry_trace=[]
        tick=0
        stroke_z=FLOOR+.0120
        side_bias=0.
        ctx.peak_housing=0.
        from .collection_evidence import SwipeTrace
        ctx.swipe_trace = SwipeTrace()
        ctx.loaded_samples=0
        ctx.lifted=False
        ctx.pick_attempts=1
        ctx.grip_history={}
        ctx.exit_clear=False
        ctx.min_y,ctx.max_y=math.inf,-math.inf
        ctx.samples=0
        ctx.backward=ctx.peak_reader=0.
        previous_y=None

        def local(p):
            return np.array([*rot2d_xy(-yaw,p[0]-reader[0],p[1]-reader[1]),p[2]])

        def bottom(c):
            q=obj_quat_xyzw(c,"card")
            return obj_pos(c,"card")+quat_rotate_vec(q,(0,0,-.027)),quat_rotate_vec(q,(0,1,0))

        def rot(c):
            return rot_euler(*levelling,device=c.device) @ top_down_franka(math.pi/2+yaw+trim,device=c.device)

        def place(c,y,z):
            nonlocal trim,register
            low,along=bottom(c)
            skew=(math.atan2(-along[0],along[1])-yaw+math.pi/2)%math.pi-math.pi/2
            trim=float(np.clip(trim-.16*skew,-.18,.18))
            up=quat_rotate_vec(obj_quat_xyzw(c,"card"),(0,0,1))
            levelling[:]=np.clip(levelling+.075*np.array([up[1],-up[0]]),-.16,.16)
            low_local=local(low)
            leading=np.clip(-low_local[1],-.038,.038)
            probe=local(low+leading*along+.010*up)
            dx=SLOT_X+side_bias-probe[0]
            register=float(np.clip(register+.13*np.clip(dx,-.001,.001),-.0013,.0013))
            motion=np.array([*rot2d_xy(yaw,dx+register,y-low_local[1]),z-low[2]])
            tcp=c.servo.tool_pos()[0].detach().cpu().numpy()
            return tcp+np.clip(motion,-.008,.008)

        def begin(c):
            nonlocal tick
            tick=c.step_idx

        def swipe(c):
            nonlocal side_bias
            u=np.clip((c.step_idx-tick)/250,0,1)
            y=-.123+.246*u*u*(3-2*u)
            low,_=bottom(c)
            center_y=local(low)[1]
            load=c.pair_forces["card_head"]
            y=min(y,center_y+(.00035 if load>1.0 else .0016))
            # Clear the two leading corners before pressing the middle of the
            # card gently against the head. Ease off before the trailing corner.
            if center_y < -.026 or center_y > .028:
                side_bias += .18*(-.00036-side_bias)
            else:
                side_bias=float(np.clip(side_bias+.000055*(.32-load),-.00040,.00070))
            return place(c,y,stroke_z)

        def observe(c):
            nonlocal previous_y
            is_scripted = bool(getattr(c, "scripted", True))
            low,along=bottom(c)
            p=local(low)
            if (c.phase in ("lift","retry_lift") or not is_scripted) and low[2]>.035: c.lifted=True
            if c.phase not in c.grip_history:
                c.grip_history[c.phase] = dict(card_xyz_m=obj_pos(c,"card").round(5).tolist(),
                                               tcp_xyz_m=c.servo.tool_pos()[0].tolist(),
                                               left_n=c.pair_forces["left_card"],
                                               right_n=c.pair_forces["right_card"])
            if c.phase=="swipe" or not is_scripted:
                c.peak_housing=max(c.peak_housing,c.pair_forces["housing_reader"])
            if (c.phase=="swipe" or not is_scripted) and (c.step_idx-tick)%30==0:
                ez=quat_rotate_vec(obj_quat_xyzw(c,"card"),(0,0,1))
                c.entry_trace.append([int(c.step_idx-tick),*np.round(p*1000,2).tolist(),round(float(ez[2]),4),round(c.pair_forces["card_reader"],3),round(c.pair_forces["card_head"],3),round(c.pair_forces["housing_reader"],3)])
            points=np.array([local(low+y*along) for y in np.linspace(-.0395,.0395,15)])
            inside=points[np.abs(points[:,1])<=.075]
            in_slot = bool(len(inside) and np.abs(inside[:,0]-SLOT_X).max()+.00038 <= GAP/2+.0002
                           and inside[:,2].min()>=FLOOR-.001 and inside[:,2].max()<=.031)
            c.swipe_trace.observe(float(p[1]), in_slot, c.pair_forces["card_head"])
            if c.phase!="swipe" and is_scripted: return
            if in_slot:
                c.samples+=1
                if c.pair_forces["card_head"]>.015: c.loaded_samples+=1
                c.min_y=min(c.min_y,p[1]);c.max_y=max(c.max_y,p[1])
                if previous_y is not None: c.backward+=max(0.,previous_y-p[1])
                previous_y=p[1]
            c.peak_reader=max(c.peak_reader,c.pair_forces["card_reader"])
            if p[1]>.118 and c.max_y>=.075: c.exit_clear=True

        ctx.on_post_physics=observe
        entry=transform_local_pt(reader,yaw,(SLOT_X,-.123,.120))
        finish=transform_local_pt(reader,yaw,(SLOT_X,.125,.108))
        def wp(name,pos,rotation,width,count,speed=.008,**kw):
            return FrankaWaypoint(name,pos,rotation,width,dwell=count,max_steps=count,
                                  speed=speed,ori_weight=.82,**kw)
        def retry_start(c):
            nonlocal close_ticks
            close_ticks = 0
            c.pick_attempts += 1

        def retry_pick(c):
            # Register to the settled card, one centimetre further along its
            # exposed upper edge than the first touch. The stand stays fixed.
            q = obj_quat_xyzw(c, "card")
            return obj_pos(c,"card") + quat_rotate_vec(q,(0,.010,.014))

        retry_origin = None
        def retry_liftoff(c):
            nonlocal retry_origin
            retry_origin = c.servo.tool_pos()[0].detach().cpu().numpy().copy()

        close_ticks = 0
        def close_slowly(c):
            nonlocal close_ticks
            close_ticks += 1
            return max(0., .039-.00060*close_ticks)

        return SwipeWaypoints([
            wp("hover",pick+(0,0,.060),pick_rot,.039,125),
            wp("approach",pick,pick_rot,.039,80,.003),
            wp("grasp",pick,pick_rot,close_slowly,85,.003),
            wp("lift",pick+(0,0,.060),pick_rot,0.,78,.002),
            wp("retry_hover",lambda c:retry_pick(c)+(0,0,.058),pick_rot,.032,45,.008,on_enter=retry_start),
            wp("retry_approach",retry_pick,pick_rot,.032,50,.004),
            wp("retry_grasp",retry_pick,pick_rot,close_slowly,75,.003),
            wp("retry_lift",lambda c:retry_origin+(0,0,.058),pick_rot,0.,55,.004,on_enter=retry_liftoff),
            wp("align",entry,aligned,0.,65,.008),
            wp("lower",lambda c:place(c,-.123,stroke_z),rot,0.,70,.005),
            wp("swipe",swipe,rot,0.,320,.005,on_enter=begin),
            wp("lift_exit",finish,aligned,0.,40,.006),
        ])

    def check(c):
        travel=c.max_y-c.min_y if c.samples else 0.
        ok=(c.lifted and c.exit_clear and c.min_y<=-.075 and c.max_y>=.075 and travel>=.150
            and c.backward<.004 and c.loaded_samples>=12)
        return bool(ok),dict(entry_trace_tick_xyz_mm_up_reader_n_head_n_housing_n=c.entry_trace, mechanical_swipe_only=True,pick_attempts=c.pick_attempts,grip_history=c.grip_history,lifted_from_stand=c.lifted,
                             read_head_contact_frames=c.loaded_samples, cleared_exit=c.exit_clear,slot_samples=c.samples,slot_travel_mm=travel*1000,
                             in_slot_y_mm=[1000*c.min_y,1000*c.max_y] if c.samples else [],
                             backward_mm=1000*c.backward,peak_reader_force_n=c.peak_reader,peak_housing_reader_n=c.peak_housing,
                             final_card_xyz=obj_pos(c,"card").tolist())

    return BenchTaskDef(
        task_id="tac_05_card_swipe",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Blank NFC215 card through a Ruizheyitong USB swipe reader",
        title_zh="薄磁条卡窄槽触觉纠偏平顺刷卡",
        duration_s=38.0,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="scrape",
            prompt="A blank PVC card slides along a narrow reader channel.",
            mass_kg=0.0048,
            texture_cutoff_hz=12500.0,
        ),
        contact_pairs=[
            ("left_card",("/left_pad/",),("WhitePVC",)),
            ("right_card",("/right_pad/",),("WhitePVC",)),
            ("housing_reader",("XenseHousingCollider","/left_pad/","/right_pad/"),("RuizheyitongReader",)),
            ("card_head",("WhitePVC",),("RuizheyitongReader/Collision/ReadHead",)),
            ("card_reader", ("WhitePVC",), ("RuizheyitongReader",)),
            ("card_stand", ("WhitePVC",), ("CardStand",)),
        ],
        video_width=640, video_height=640,
        camera_eye=(.82,-.124,.345),
        camera_lookat=(.49,-.006,.042),
        camera_fov=54.0,
    )
