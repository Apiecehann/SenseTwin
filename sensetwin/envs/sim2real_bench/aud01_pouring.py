"""Blind pouring with a single fixed-mass PBF liquid."""

import math

import numpy as np

from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

from .aud01_liquid import Liquid
from .aud01_motion import controller, setup
from .aud01_observe import TARGET
from .aud01_props import ceramic_cup, pitcher
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import (
    EpisodeSpec,
    pose7_from_xyzyaw,
    sample_arm_joint_noise,
)
from .task_kit import (
    obj_pos,
    obj_quat_xyzw,
    quat_up_z,
    rigid_cfg,
)


def pose(c):
    return np.r_[obj_pos(c, "kettle"), obj_quat_xyzw(c, "kettle")]


def start(c):
    params = c.ep_spec.params
    pre = params.get("pre_fill_ml", 1.44 * params.get("pre_fill_drops", 0))
    liquid = Liquid(c.device, pose(c), obj_pos(c, "mug"), pre)
    c.continuum_water = liquid
    surface = None
    if c.scripted and "camera_scene" in c.scene.sensors:
        from .aud01_water_surface import Surface

        surface = Surface(c, liquid)

    def advance(ctx, t):
        liquid.advance(pose(ctx), obj_pos(ctx, "mug"), t - liquid.time)
        if surface is not None and abs(t - ctx.time_s - ctx.dt) < 1e-7:
            surface.publish_mesh(
                liquid.kettle[:3], liquid.kettle[3:], liquid.cup
            )

    c.on_contact_substep = advance


def return_metrics(c):
    if c.turn is None:
        return {"turn": None, "post_turn_gain_ml": None}
    gain = c.continuum_water.latest.cup_ml - c.turn.cup_ml
    return {"turn": vars(c.turn), "post_turn_gain_ml": gain}


def check(c):
    liquid = c.continuum_water
    v = liquid.latest
    gain = v.cup_ml - liquid.initial.cup_ml
    up = quat_up_z(obj_quat_xyzw(c, "kettle"))
    ok = all(
        (
            abs(v.cup_ml - TARGET) <= 2.88,
            gain >= 4.32,
            up > 0.92,
            c.turn is not None,
        )
    )
    return bool(ok), {
        "target_ml": TARGET,
        "retained_ml": v.cup_ml,
        "pre_fill_ml": liquid.initial.cup_ml,
        "net_transfer_ml": gain,
        "outside_ml": v.outside_ml,
        **return_metrics(c),
        "kettle_ml": v.kettle_ml,
        "spout_above_rim_min_mm": round(float(c.rim_clearance) * 1000, 2)
        if math.isfinite(c.rim_clearance)
        else None,
        "pitcher_up_z_at_release": c.release_up,
        "pitcher_up_z": round(up, 3),
        "phase_frames": c.phase_frames,
        "bilateral_grasp_peak_n": max(
            (min(f) for f in c.pinch_loads), default=0.0
        ),
    }


def render_silver(stage):
    from pxr import Gf, Sdf, UsdLux

    from .aud01_water_surface import author_omniglass_water_prim

    author_omniglass_water_prim(stage)
    light = UsdLux.RectLight.Define(
        stage, "/World/envs/env_0/LabStudio/PitcherStrip"
    )
    light.CreateWidthAttr(0.72)
    light.CreateHeightAttr(0.90)
    light.CreateIntensityAttr(1500.0)
    light.CreateSpecularAttr(1.4)
    light.CreateDiffuseAttr(0.12)
    light.GetPrim().CreateAttribute(
        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool
    ).Set(False)
    light.AddTranslateOp().Set(Gf.Vec3d(1.32, -0.62, 0.31))
    light.AddOrientOp().Set(
        Gf.Quatf(
            Gf.Rotation(
                Gf.Vec3d(0, 0, -1), Gf.Vec3d(-0.86, 0.56, -0.17)
            ).GetQuat()
        )
    )
    wlight = UsdLux.RectLight.Define(
        stage, "/World/envs/env_0/LabStudio/WaterFresnelStrip"
    )
    wlight.CreateWidthAttr(0.55)
    wlight.CreateHeightAttr(0.85)
    wlight.CreateIntensityAttr(1350.0)
    wlight.CreateSpecularAttr(1.8)
    wlight.CreateDiffuseAttr(0.35)
    wlight.GetPrim().CreateAttribute(
        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool
    ).Set(False)
    wlight.AddTranslateOp().Set(Gf.Vec3d(0.72, 0.58, 0.66))
    wlight.AddOrientOp().Set(
        Gf.Quatf(
            Gf.Rotation(
                Gf.Vec3d(0, 0, -1), Gf.Vec3d(-0.38, -0.76, -0.52)
            ).GetQuat()
        )
    )


def pouring():
    pitcher_xy = (0.47, -0.11)
    cup_xy = (0.48, 0.09)

    def poses(pitch, cup):
        out = {
            "kettle": pose7_from_xyzyaw(*pitch, 0.001, 0),
            "mug": pose7_from_xyzyaw(*cup, 0, 0),
        }

        return out

    bank = WeldBank(
        [
            Weld(
                "handle_grasp",
                "Robot/gripper/Geometry/base_mount/base",
                "PourKettle",
                False,
            )
        ],
        1,
    )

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
            }
        )
        out = {
            "kettle": rigid_cfg(
                "PourKettle", pitcher(), (*pitcher_xy, 0.001)
            ),
            "mug": rigid_cfg(
                "OpaqueMug", ceramic_cup(), (*cup_xy, 0), kinematic=True
            ),
        }
        return out

    def sample(rng, variant_id, seed):
        p = np.array(pitcher_xy) + rng.uniform(-0.012, 0.012, 2)
        c = np.array(cup_xy) + rng.uniform(-0.012, 0.012, 2)

        pre = float(rng.choice([0.0, 2.88, 5.76]))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses=poses(p, c),
            robot_joint_noise=sample_arm_joint_noise(
                rng, "franka_robotiq", scale_rad=0.016
            ),
            params={
                "pre_fill_ml": pre,
                "pitcher_xy": p.tolist(),
                "cup_xy": c.tolist(),
            },
        )

    def factory(ctx):
        par = ctx.ep_spec.params
        p = np.array(par.get("pitcher_xy", pitcher_xy))
        cup = np.array(par.get("cup_xy", cup_xy))

        setup(ctx, bank)
        policy = controller(ctx, p, cup)
        start(ctx)
        return policy

    from .score_pouring import Pouring

    definition = task(entities, sample, factory)
    definition.weld_bank = bank
    definition._audio_tracker = Pouring
    return definition


def task(entities, sample, factory):
    return BenchTaskDef(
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
            prompt="Water from a silver milk pitcher splashes "
            "into a tall ceramic tumbler, its air-column "
            "resonance rising with the water level.",
        ),
        contact_pairs=[
            (
                "left_handle",
                ("/left_pad/",),
                ("/PourKettle/Collision/col_handle",),
            ),
            (
                "right_handle",
                ("/right_pad/",),
                ("/PourKettle/Collision/col_handle",),
            ),
        ],
        camera_eye=(1.09, -0.265, 0.50),
        camera_lookat=(0.51, -0.012, 0.106),
        camera_fov=44.0,
        video_width=640,
        video_height=640,
    )
