"""Finalized Audio Suite for the purchased tabletop apparatus."""
from __future__ import annotations
import math

from .aud01_props import microphone
from .aud01_pouring import pouring
from .aud02_counting import pill_counting
from .aud03_sorting import shake_sort
from .aud04_spatula_scrape import spatula_scrape
from .aud05_tuning import tuning
from .harness import BenchTaskDef
from .task_kit import rigid_cfg, yaw_quat


def _with_microphone(task, *, required_events=None):
    build = task.build_entities
    pos = {
        "aud_05_bimanual_ukulele_tuning": (.620, .145, 0.),
        "aud_03_shake_classify_canister": (.725, .098, 0.),
    }.get(task.task_id, (.731, .095, 0.))
    yaw = math.atan2(-pos[1], .465 - pos[0])

    orig_var = task.build_entities_variant

    def entities():
        return {**build(), "microphone": rigid_cfg("BOYA_BY_MM1", microphone(), pos, yaw_quat(yaw), kinematic=True)}

    if orig_var is not None:
        task.build_entities_variant = lambda vid=0: {**orig_var(vid), "microphone": rigid_cfg("BOYA_BY_MM1", microphone(), pos, yaw_quat(yaw), kinematic=True)}

    make_controller = task.controller_factory
    assess = task.check_success

    def controller(ctx):
        policy = make_controller(ctx)
        on_step = ctx.on_post_physics
        ctx.phase_start_s = {}

        def record(c):
            c.phase_start_s.setdefault(c.phase, round(c.time_s, 4))
            if on_step is not None:
                on_step(c)

        ctx.on_post_physics = record
        return policy

    def check(ctx):
        if required_events and required_events not in vars(ctx):
            raise RuntimeError(
                f"{task.task_id} cannot score without {required_events} "
                "events. Only the scripted controller tracks them. "
                "Choose another task for policy evaluation."
            )
        ok, metrics = assess(ctx)
        return ok, {**metrics, "phase_start_s": ctx.phase_start_s}

    if task.robot_mode == "franka_robotiq":
        previous_hook = task.post_scene_hook

        def light_metal(stage):
            from pxr import UsdLux
            if previous_hook is not None:
                previous_hook(stage)
            root = "/World/envs/env_0/LabStudio/Light_"
            # Large low fill cards give the vertical satin metal a broad highlight.
            fill = UsdLux.RectLight.Get(stage, root + "FrontFill")
            fill.GetWidthAttr().Set(1.30)
            fill.GetHeightAttr().Set(1.22)
            fill.GetIntensityAttr().Set(850.)
            fill.GetSpecularAttr().Set(2.4)
            rim = UsdLux.RectLight.Get(stage, root + "RimSpec")
            rim.GetHeightAttr().Set(0.75)
            rim.GetSpecularAttr().Set(1.8)

        task.post_scene_hook = light_metal
    task.build_entities = entities
    task.controller_factory = controller
    task.check_success = check
    return task


def task_aud_01_blind_pouring_sim26():
    return _with_microphone(pouring(), required_events="received")


def task_aud_02_pill_counting():
    return _with_microphone(pill_counting(), required_events="unpacked")


def task_aud_03_shake_classify_canister():
    return _with_microphone(shake_sort())


def task_aud_05_bimanual_ukulele_tuning():
    return _with_microphone(tuning())



def task_aud_04_spatula_scrape():
    return _with_microphone(spatula_scrape())


def get_audio_sim26_tasks() -> list[BenchTaskDef]:
    return [
        task_aud_01_blind_pouring_sim26(),
        task_aud_02_pill_counting(),
        task_aud_03_shake_classify_canister(),
        task_aud_04_spatula_scrape(),
        task_aud_05_bimanual_ukulele_tuning(),
    ]
