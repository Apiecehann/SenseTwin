"""Configure the A04 entities and sample their reset poses."""

from __future__ import annotations

import math

import numpy as np

from .aud04_assets import (
    HANDLE_REST_Z,
    HIDDEN_PADS_MM,
    TASK_ID,
    _make_a04_assets,
)
from .randomization import (
    EpisodeSpec,
    pose7_from_xyzyaw,
    sample_arm_joint_noise,
)
from .sim26_common import sim26_rigid_cfg
from .tac_01_fragile_chip import PLATE_FLOOR_Z

def_src = (0.495, -0.075)
def_tgt = (0.495, +0.165)
def_rack = (0.375, -0.245)


def entities_variant(vid: int = 0):
    v = int(vid) % len(HIDDEN_PADS_MM)
    pad_h = HIDDEN_PADS_MM[v] / 1000.0
    pad_usd, src_usd, tgt_usd, patty_usd, spat_usd, rack_usd = (
        _make_a04_assets(v)
    )
    return {
        "riser_pad": sim26_rigid_cfg(
            "HiddenSiliconePad",
            pad_usd,
            (def_src[0], def_src[1], 0.0),
            task_id=TASK_ID,
            slot="riser_pad",
            kinematic=True,
        ),
        "source_plate": sim26_rigid_cfg(
            "Aud04SourcePlate",
            src_usd,
            (def_src[0], def_src[1], pad_h),
            task_id=TASK_ID,
            slot="source_plate",
            kinematic=True,
        ),
        "target_plate": sim26_rigid_cfg(
            "Aud04TargetPlate",
            tgt_usd,
            (def_tgt[0], def_tgt[1], 0.0),
            task_id=TASK_ID,
            slot="target_plate",
            kinematic=True,
        ),
        "patty": sim26_rigid_cfg(
            "BeechThinPatty",
            patty_usd,
            (def_src[0], def_src[1], pad_h + PLATE_FLOOR_Z + 0.0003),
            task_id=TASK_ID,
            slot="patty",
            linear_damping=0.8,
            angular_damping=1.0,
        ),
        "spatula_rack": sim26_rigid_cfg(
            "SpatulaRestRack",
            rack_usd,
            (def_rack[0], def_rack[1], 0.0),
            task_id=TASK_ID,
            slot="spatula_rack",
            kinematic=True,
        ),
        "spatula": sim26_rigid_cfg(
            "ThinSteelSpatula",
            spat_usd,
            (def_rack[0], def_rack[1], HANDLE_REST_Z),
            task_id=TASK_ID,
            slot="spatula",
            anchor="center",
            linear_damping=0.8,
            angular_damping=1.8,
        ),
    }


def sample_episode(
    rng: np.random.Generator, variant_id: int, seed: int
) -> EpisodeSpec:
    # The mesh thickness is fixed at scene creation. Recess its base so the
    # top supports the plate at the sampled height, including flush at zero.
    pad_mm = HIDDEN_PADS_MM[int(variant_id) % len(HIDDEN_PADS_MM)]
    mesh_pad_height = max(0.0006, pad_mm / 1000.0)
    extra_pad_m = (
        float(rng.choice([0.0, 0.004, 0.008, 0.012]))
        if variant_id == 0
        else (pad_mm / 1000.0)
    )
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
            "riser_pad": pose7_from_xyzyaw(
                sx, sy, extra_pad_m - mesh_pad_height, 0.0
            ),
            "source_plate": pose7_from_xyzyaw(sx, sy, extra_pad_m, 0.0),
            "target_plate": pose7_from_xyzyaw(tx, ty, 0.0, 0.0),
            "patty": pose7_from_xyzyaw(
                px,
                py,
                extra_pad_m + PLATE_FLOOR_Z + 0.0003,
                float(rng.uniform(-math.pi, math.pi)),
            ),
            "spatula_rack": pose7_from_xyzyaw(rx, ry, 0.0, 0.0),
            "spatula": pose7_from_xyzyaw(rx, ry, HANDLE_REST_Z, 0.0),
        },
        robot_joint_noise=sample_arm_joint_noise(
            rng, "franka_robotiq", scale_rad=0.018
        ),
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
    if spec is None:
        return def_src, def_tgt, def_src, def_rack, 0.008
    if "src_xy" in spec.params:
        p = spec.params
        return (
            (float(p["src_xy"][0]), float(p["src_xy"][1])),
            (float(p["tgt_xy"][0]), float(p["tgt_xy"][1])),
            (float(p["patty_xy"][0]), float(p["patty_xy"][1])),
            (float(p["rack_xy"][0]), float(p["rack_xy"][1])),
            float(p["hidden_pad_m"]),
        )
    return def_src, def_tgt, def_src, def_rack, 0.008
