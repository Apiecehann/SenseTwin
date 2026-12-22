"""Define the A04 plate scrape and patty transfer benchmark."""

from __future__ import annotations

import numpy as np

from .aud04_assets import HIDDEN_PADS_MM, TASK_ID
from .aud04_controller import factory
from .aud04_scene import _spec, entities_variant, sample_episode
from .harness import BenchTaskDef, TaskAudioMeta
from .task_kit import obj_pos


def check(ctx):
    _, t_xy, _, _, hidden_pad_m = _spec(ctx)
    pp = obj_pos(ctx, "patty")
    dist_tgt = float(np.hypot(pp[0] - t_xy[0], pp[1] - t_xy[1]))
    in_plate_z = 0.003 <= float(pp[2]) <= 0.025
    no_overpress = ctx.peak_scrape_force_n < 14.0
    sufficient_contact = ctx.scrape_contact_steps >= 10
    ok = all((dist_tgt <= 0.068, in_plate_z, no_overpress, sufficient_contact))
    return bool(ok), {
        "hidden_pad_mm": round(hidden_pad_m * 1000.0, 1),
        "patty_target_dist_mm": round(dist_tgt * 1000.0, 2),
        "patty_final_z_m": round(float(pp[2]), 4),
        "scrape_contact_steps": int(ctx.scrape_contact_steps),
        "mean_scrape_force_n": round(
            float(np.mean(ctx.scrape_forces)) if ctx.scrape_forces else 0.0, 3
        ),
        "peak_scrape_force_n": round(float(ctx.peak_scrape_force_n), 3),
        "latched_touchdown": ctx.latched_handle_z is not None,
    }


def spatula_scrape() -> BenchTaskDef:
    from .score_aud import Scrape

    task = BenchTaskDef(
        task_id=TASK_ID,
        modality="audio",
        robot_mode="franka_robotiq",
        title_en=(
            "Thin-Blade Stainless Spatula Acoustic Grazing Scrape"
            " & Patty Transfer"
        ),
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
            prompt=(
                "A thin stainless steel spatula blade grazes and scrapes "
                "smoothly across a matte stoneware plate to scoop up a "
                "wooden disc and set it onto an adjacent plate."
            ),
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
    task._audio_tracker = Scrape
    return task
