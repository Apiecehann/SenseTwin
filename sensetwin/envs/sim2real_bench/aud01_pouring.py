"""Contact-driven pouring with free Newton water parcels in an open V-spout pitcher."""

import math
from functools import lru_cache

import numpy as np

from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank, relative_pose

from .aud01_props import ceramic_cup, export, pitcher
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from sensetwin.robots.robotiq import width_for_angle
from .servos import top_down_franka
from .task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    poise_ready,
    obj_pos,
    quat_up_z,
    obj_quat_xyzw,
    rigid_cfg,
)


from .aud01_water_surface import PourContinuumWater, author_omniglass_water_prim


@lru_cache(None)
def water():
    from pxr import UsdGeom
    a = MeshAsset("WaterDrop", mass_kg=0.00144)
    a.set_friction(0.025, 0.015, 0.005)
    mat = a.mat("water", (0.78, 0.91, 0.98), roughness=0.018, opacity=0.01, ior=1.333)
    a.add_lathe("bead", [(0, -0.0010), (0.0008, 0.0), (0, 0.0010)], mat, segments=12)
    vis = a.stage.GetPrimAtPath(f"{a.root_path}/Visual")
    if vis.IsValid():
        UsdGeom.Imageable(vis).MakeInvisible()
    a.add_col_sphere("parcel", (0, 0, 0), 0.007)
    return export(a)


@lru_cache(None)
def meniscus():
    from pxr import UsdGeom
    a = MeshAsset("WaterMeniscus", mass_kg=0.001, kinematic=True)
    mat = a.mat("clear_water", (0.75, 0.90, 0.97), roughness=0.018, opacity=0.01, ior=1.333)
    a.add_lathe("surface", [(0, -0.002), (0.026, -0.002), (0.026, 0.0), (0, 0.0)], mat, segments=24)
    vis = a.stage.GetPrimAtPath(f"{a.root_path}/Visual")
    if vis.IsValid():
        UsdGeom.Imageable(vis).MakeInvisible()
    a.add_col_cylinder("free_surface", (0, 0, -0.0003), 0.0285, 0.0006)
    return export(a)


def pouring():
    pitcher_xy = (0.47, -0.11)
    cup_xy = (0.48, 0.09)
    count = 18
    handle = np.array([0, -0.064, 0.050])

    def render_silver(stage):
        from pxr import Gf, Sdf, UsdLux
        author_omniglass_water_prim(stage)
        # A low white strip gives the stonewashed sidewall a reflected highlight.
        light = UsdLux.RectLight.Define(stage,"/World/envs/env_0/LabStudio/PitcherStrip")
        light.CreateWidthAttr(0.72)
        light.CreateHeightAttr(0.90)
        light.CreateIntensityAttr(1500.)
        light.CreateSpecularAttr(1.4)
        light.CreateDiffuseAttr(0.12)
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        light.AddTranslateOp().Set(Gf.Vec3d(1.32, -0.62, 0.31))
        light.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,-1),Gf.Vec3d(-.86,.56,-.17)).GetQuat()))
        # Dedicated refractive water rim/fill softbox so OmniGlass (IOR=1.333) stream & pitcher interior gleam with crisp Fresnel caustics
        wlight = UsdLux.RectLight.Define(stage, "/World/envs/env_0/LabStudio/WaterFresnelStrip")
        wlight.CreateWidthAttr(0.55)
        wlight.CreateHeightAttr(0.85)
        wlight.CreateIntensityAttr(1350.)
        wlight.CreateSpecularAttr(1.8)
        wlight.CreateDiffuseAttr(0.35)
        wlight.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        wlight.AddTranslateOp().Set(Gf.Vec3d(0.72, 0.58, 0.66))
        wlight.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,-1),Gf.Vec3d(-.38,-.76,-.52)).GetQuat()))

    def poses(pitch, cup, pre):
        out = {"kettle": pose7_from_xyzyaw(*pitch, 0.001, 0), "mug": pose7_from_xyzyaw(*cup, 0, 0)}
        for i in range(count):
            # The liquid remaining in the pitcher is one finite-volume reservoir.
            # Preallocate its outlet parcels outside the workcell until emitted.
            origin = cup if i < pre else (1.8 + i * 0.025, 0.0)
            j = i if i < pre else i - pre
            theta = (j % 6) * math.pi / 3 + (j // 6) * 0.4
            out[f"drop_{i}"] = pose7_from_xyzyaw(
                origin[0] + 0.017 * math.cos(theta),
                origin[1] + 0.017 * math.sin(theta),
                0.017 + 0.015 * (j // 6) if i < pre else -0.35,
                0,
            )
        return out

    bank = WeldBank([Weld("handle_grasp", "Robot/gripper/Geometry/base_mount/base", "PourKettle", False)], 1)

    def entities():
        bank.bind()
        bind_materials(
            {
                "*/PourKettle/Collision/col_handle*": {
                    "condim": 6,
                    "mu": 1.15,
                    "mu_torsional": 0.009,
                    "mu_rolling": 0.001,
                    "priority": 1,
                },
                "*/WaterDrop_*/Collision/parcel": {"condim": 3, "mu": 0.025, "priority": 2},
            }
        )
        initial = poses(pitcher_xy, cup_xy, 0)
        out = {
            "kettle": rigid_cfg("PourKettle", pitcher(), (*pitcher_xy, 0.001)),
            "mug": rigid_cfg("OpaqueMug", ceramic_cup(), (*cup_xy, 0), kinematic=True),
        }
        out["liquid_level"] = rigid_cfg("WaterMeniscus", meniscus(), (*cup_xy, -0.10), kinematic=True)
        for i in range(count):
            out[f"drop_{i}"] = rigid_cfg(
                f"WaterDrop_{i}", water(), initial[f"drop_{i}"][:3], linear_damping=0.008
            )
        return out

    def sample(rng, variant_id, seed):
        p = np.array(pitcher_xy) + rng.uniform(-0.012, 0.012, 2)
        c = np.array(cup_xy) + rng.uniform(-0.012, 0.012, 2)
        pre = int(rng.choice([0, 2, 4]))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses=poses(p, c, pre),
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.016),
            params={"pre_fill_drops": pre, "pitcher_xy": p.tolist(), "cup_xy": c.tolist()},
        )

    def factory(ctx):
        par = ctx.ep_spec.params
        p = np.array(par.get("pitcher_xy", pitcher_xy))
        cup = np.array(par.get("cup_xy", cup_xy))
        import warp as wp
        eq_m = ctx.sim.physics_manager.get_model().mujoco
        h_row = bank.rows["handle_grasp"][0]
        for arr_eq, vals_eq in ((eq_m.eq_solimp, [.996, .999, .0015, .5, 2.]), (eq_m.eq_solref, [.008, 1.])):
            t_eq = wp.to_torch(arr_eq)
            t_eq[h_row] = t_eq.new_tensor(vals_eq)
        bank.reset()
        ctx.handle_locked = False
        ctx.locked_grip = 0.0038
        ctx.pinch_loads = []
        from .score_pouring import initialize, outlet
        initialize(ctx)
        pre = par.get("pre_fill_drops", 0)
        ctx.current_angle = 0.0
        ctx.measured_lever = None

        def measure(c):
            if c.phase == "grasp_handle" and not c.handle_locked:
                c.pinch_loads.append(
                    [round(c.pair_forces.get(k, 0.0), 3) for k in ("left_handle", "right_handle")]
                )
                f_l = c.pair_forces.get("left_handle", 0.0)
                f_r = c.pair_forces.get("right_handle", 0.0)
                cur_g = float(getattr(c.servo, "_cmd_grip", 0.032) or 0.032)
                if min(f_l, f_r) > 0.025 or (max(f_l, f_r) > 0.025 and cur_g <= 0.0075) or (len(c.pinch_loads) >= 12 and cur_g <= 0.0045):
                    hand = c.servo.robot.data.body_link_pose_w.torch[:, c.servo.hand_id]
                    bank.set_enabled(
                        "handle_grasp",
                        True,
                        relative_poses=relative_pose(hand, c.scene["kettle"].data.root_link_pose_w.torch),
                    )
                    c.handle_locked = True
                    meas_ang = float(c.servo.robot.data.joint_pos.torch[0, c.servo.driver_ids[0]].item())
                    c.locked_grip = float(width_for_angle(meas_ang)) + 0.0004
                    c.servo._cmd_grip = c.locked_grip
            if c.phase == "release_handle" and c.handle_locked:
                c.release_up = quat_up_z(obj_quat_xyzw(c, "kettle"))
                bank.set_enabled("handle_grasp", False)
                c.handle_locked = False

        ctx.on_post_physics = measure

        def angle(c):
            return math.radians(c.current_angle)

        def orientation(c):
            return top_down_franka(yaw=math.pi / 2, roll=-angle(c), device=c.device)

        def pivot(c):
            # Derive the rigid lever arm from the loaded handle after the lift.
            # Command the TCP that places the real V-spout at the desired outlet.
            rot = c.servo.hand_rot()[0].detach().cpu().numpy()
            tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
            lip = outlet(c)
            if c.measured_lever is None:
                c.measured_lever = rot.T @ (lip - tcp)
            else:
                c.measured_lever += 0.12 * (rot.T @ (lip - tcp) - c.measured_lever)
            desired_rot = orientation(c).detach().cpu().numpy()
            receiver = obj_pos(c, "mug")
            height = 0.166 + 0.078 * max(0.0, 1 - c.current_angle / 70)
            target = receiver + np.array([0, -0.002, height])
            return target - desired_rot @ c.measured_lever + np.clip(0.24 * (target - lip), -0.012, 0.012)

        flat = top_down_franka(yaw=math.pi / 2, device=ctx.device)

        poise_ready(ctx, [(ctx.servo, (0.45, -0.14, 0.165), flat, 0.032)], symmetric_jaws=False)
        ctx.continuum_water = PourContinuumWater(ctx, pre_drops=pre)

        def tilt(c, k):
            if len(c.received) >= c.target_parcels:
                c.cutoff = True
            lip = outlet(c)
            receiver = obj_pos(c, "mug")
            aligned = np.linalg.norm(lip[:2] - receiver[:2]) < 0.013
            limit = 100 if aligned or c.current_angle >= 76 else 72
            if c.flow_angle is not None:
                limit = c.flow_angle
            step = -2.4 if c.cutoff else (1.15 if c.current_angle < 70 else 0.70)
            c.current_angle = float(np.clip(c.current_angle + step, 0, limit))

        ctx.cutoff = False
        w = [
            FrankaWaypoint(
                "hover_handle",
                (p[0], p[1] + handle[1], 0.145),
                flat,
                0.032,
                dwell=5,
                ori_tol=0.07,
                speed=0.007,
                max_steps=95,
            ),
            FrankaWaypoint(
                "descend_handle",
                lambda c: obj_pos(c, "kettle") + handle,
                flat,
                0.031,
                tol=0.006,
                ori_tol=0.08,
                speed=0.010,
                max_steps=68,
            ),
            FrankaWaypoint(
                "grasp_handle", lambda c: obj_pos(c, "kettle") + handle, flat, lambda c: c.locked_grip, dwell=15, max_steps=26
            ),
            FrankaWaypoint(
                "lift_pitcher", (p[0], p[1] + handle[1], 0.172), flat, lambda c: c.locked_grip, speed=0.007, dwell=4, max_steps=40
            ),
            FrankaWaypoint("align_spout", pivot, flat, lambda c: c.locked_grip, dwell=6, max_steps=54),
            FrankaWaypoint(
                "tip_and_listen", pivot, orientation, lambda c: c.locked_grip, on_step=tilt, dwell=265, max_steps=265
            ),
            FrankaWaypoint(
                "untilt_clear",
                (cup[0], cup[1] - 0.11, 0.203),
                flat,
                lambda c: c.locked_grip,
                speed=0.007,
                ori_tol=0.09,
                dwell=8,
                max_steps=60,
            ),
            FrankaWaypoint(
                "return_over", (p[0], p[1] + handle[1], 0.155), flat, lambda c: c.locked_grip, speed=0.007, dwell=4, max_steps=40
            ),
            FrankaWaypoint(
                "place_pitcher", (p[0], p[1] + handle[1], 0.052), flat, lambda c: c.locked_grip, speed=0.004, tol=0.004, dwell=14, max_steps=65
            ),
            FrankaWaypoint(
                "release_handle", (p[0], p[1] + handle[1], 0.052), flat, 0.032, dwell=16, max_steps=24
            ),
            FrankaWaypoint("retract", (p[0], p[1] + handle[1] - 0.015, 0.135), flat, 0.032, speed=0.006),
        ]
        for wp in w:
            wp.symmetric_jaws = False
            wp.ori_weight = 0.65

        return FrankaWaypointController(w)

    def check(c):
        pre = c.ep_spec.params.get("pre_fill_drops", 0)
        n = len(c.received)
        up = quat_up_z(obj_quat_xyzw(c, "kettle"))
        success = all((abs(n - c.target_parcels) <= 2, n - pre >= 3,
                       up > .92, c.flow_stopped))
        return success, {
            "target_parcels": c.target_parcels,
            "retained_parcels": n,
            "pre_fill_parcels": pre,
            "net_transfer_ml": round((n - pre) * 1.44, 2),
            "cutoff_triggered": c.flow_stopped,
            "steady_flow_angle_deg":c.flow_angle,
            "emitted_parcels": c.next_parcel - pre,
            "discharge_times_s": c.discharge_times,
            "spout_above_rim_min_mm": round(float(c.rim_clearance) * 1000, 2) if math.isfinite(c.rim_clearance) else None,
            "pitcher_up_z_at_release": c.release_up,
            "peak_flow_offset_mm": round(float(c.outlet_peak_error_mm), 2),
            "discharge_xyz_relative_to_cup_mm": c.outlet_offsets,
            "liquid_model": "finite-volume reservoirs coupled by free Newton parcels and physical wetting",
            "wetting_xyz_relative_to_cup_m": c.wetting_points,
            "first_free_flight_samples_m": c.flow_samples,
            "pitcher_up_z": round(up, 3),
            "phase_frames": c.phase_frames,
            "bilateral_grasp_peak_n": max((min(f) for f in c.pinch_loads), default=0.0),
        }

    from .score_pouring import Pouring

    task = BenchTaskDef(
        task_id="aud_01_blind_pouring",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Blind water pouring by air-column resonance",
        title_zh="听气柱共振定量倒水",
        duration_s=22.0,
        build_entities=entities,
        post_scene_hook=render_silver,
        sample_episode=sample,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="fluid",
            mass_kg=0.22,
            cavity_pitch_hz=(670.0, 735.0),
            prompt="Water from a silver milk pitcher splashes into a tall ceramic tumbler, its air-column resonance rising with the water level.",
        ),
        contact_pairs=[
            *((f"wet_{i}", (f"/WaterDrop_{i}/",), ("OpaqueMug", "WaterMeniscus")) for i in range(count)),
            ("left_handle", ("/left_pad/",), ("/PourKettle/Collision/col_handle",)),
            ("right_handle", ("/right_pad/",), ("/PourKettle/Collision/col_handle",)),
        ],
        camera_eye=(1.09, -0.265, 0.50),
        camera_lookat=(0.51, -0.012, 0.106),
        camera_fov=44.0,
        video_width=640,
        video_height=640,
    )
    task.weld_bank = bank
    task._audio_tracker = Pouring
    return task
