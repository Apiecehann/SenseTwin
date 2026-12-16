"""Group episodes for matched causal interventions."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

_CANONICAL_STRATUM_ENTITY: dict[str, str] = {
    "3d_01_stack_blocks_three": "block_base",
    "3d_02_hang_mug": "mug",
    "3d_03_roofed_bookshelf": "target_book",
    "3d_04_cabinet_door_place": "block",
    "3d_05_tulip_vase": "rose",
    "3d_06_bimanual_pen_capping": "body_red",
    "3d_07_bimanual_fold_glasses": "glasses",
    "tac_07_bimanual_damped_box": "base",
}


def extract_episode_causal_stratum(
    task_id: str,
    variant_id: int,
    ep_params: Mapping[str, Any] | None = None,
    object_poses: np.ndarray | None = None,
    *,
    entity_poses: Mapping[str, Any] | None = None,
) -> str:
    """Determines the task-specific physical causal condition stratum for `swap_same` vs `swap_mismatch` pairing.

    Continuous physical stop/torque parameters (such as O01 `hidden_washer_m` in `[2, 5] mm` or T08 `breakaway_nm`)
    are binned into predefined physical regime bands so 50-seed suites have balanced multi-seed strata with zero singletons.
    When `entity_poses` is provided, selects an explicit named primary entity independent of dict insertion vs sort order.
    """
    params = dict(ep_params or {})
    if "initial_cents" in params:
        return "pitch_sharp" if float(params["initial_cents"]) >= 0.0 else "pitch_flat"
    if "n_target" in params:
        return f"n_target_{int(params['n_target'])}"
    if "pre_fill_drops" in params:
        return f"pre_fill_{int(params['pre_fill_drops'])}"
    if "hidden_pad_m" in params:
        # Discrete {0, 4, 8, 12} mm pad heights in A04; bin to nearest 2 mm band if continuous
        pad_mm = float(params["hidden_pad_m"]) * 1000.0
        band_mm = int(round(pad_mm / 4.0) * 4)
        return f"hidden_pad_{band_mm}.0mm"
    if "hidden_washer_m" in params:
        # O01 samples hidden_washer_m ~ Uniform(2.0 mm, 5.0 mm): predefined 1 mm physical thickness bands
        w_mm = float(params["hidden_washer_m"]) * 1000.0
        if w_mm < 3.0:
            return "washer_thin_2to3mm"
        if w_mm < 4.0:
            return "washer_mid_3to4mm"
        return "washer_thick_4to5mm"
    if "contents" in params:
        return "contents_" + "_".join(str(x) for x in params["contents"])
    if "size_profile" in params:
        return f"profile_{params['size_profile']}"
    if "breakaway_nm" in params:
        return "breakaway_hi" if float(params["breakaway_nm"]) >= 0.102 else "breakaway_lo"
    if "peg_len_m" in params:
        peg_mm = round(float(params["peg_len_m"]) * 1000.0, 1)
        return f"peg_{peg_mm}mm"
    if "reader_yaw_deg" in params:
        return "reader_yaw_pos" if float(params["reader_yaw_deg"]) >= 0.0 else "reader_yaw_neg"
    if "cracked_bowl_idx" in params:
        return f"cracked_{int(params['cracked_bowl_idx'])}"
    if "velcro_idx" in params:
        return f"velcro_{int(params['velcro_idx'])}"
    if "has_beads" in params:
        return f"beads_{int(bool(params['has_beads']))}"
    if "turns_to_free" in params:
        return "turns_hi" if float(params["turns_to_free"]) >= 1.5 else "turns_lo"
    if "snag_y_frac" in params:
        return "snag_hi" if float(params["snag_y_frac"]) >= 0.5 else "snag_lo"
    for disc_key in (
        "target_count",
        "pill_count",
        "target_clicks",
        "detent_pitch_deg",
        "roughness_class",
        "surface_id",
        "f_crush_n",
    ):
        if disc_key in params:
            val = params[disc_key]
            if isinstance(val, float):
                thresh = 1.70 if disc_key == "f_crush_n" else 30.0
                return f"{disc_key}_hi" if val >= thresh else f"{disc_key}_lo"
            return f"{disc_key}_{val}"
    for cont_key in (
        "target_fill",
        "target_level",
        "perch_dxy",
        "insert_offset_mm",
        "stand_azimuth_deg",
        "socket_thread_yaw",
    ):
        if cont_key in params:
            val = params[cont_key]
            lead = float(val[0]) if isinstance(val, (list, tuple)) else float(val)
            return f"{cont_key}_pos" if lead >= 0.0 else f"{cont_key}_neg"
    if "jack_h_mm" in params or int(variant_id) != 0:
        return f"variant_{int(variant_id)}"

    primary_pose: np.ndarray | None = None
    if entity_poses:
        pref_key = _CANONICAL_STRATUM_ENTITY.get(task_id)
        chosen_key = pref_key if (pref_key is not None and pref_key in entity_poses) else sorted(entity_poses)[0]
        primary_pose = np.asarray(entity_poses[chosen_key], dtype=np.float64).reshape(-1)
    elif object_poses is not None and object_poses.size > 0:
        primary_pose = np.asarray(object_poses, dtype=np.float64).reshape(-1)

    if task_id == "3d_05_tulip_vase" and primary_pose is not None and primary_pose.size >= 1:
        return "rose_x_far" if float(primary_pose[0]) >= 0.445 else "rose_x_near"
    if primary_pose is not None and primary_pose.size >= 7:
        qx, qy, qz, qw = (
            float(primary_pose[3]),
            float(primary_pose[4]),
            float(primary_pose[5]),
            float(primary_pose[6]),
        )
        qnorm = qx * qx + qy * qy + qz * qz + qw * qw
        if qnorm > 0.5:
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if abs(yaw) > 1e-6:
                return f"v{int(variant_id)}_yaw_pos" if yaw >= 0.0 else f"v{int(variant_id)}_yaw_neg"
    if primary_pose is not None and primary_pose.size >= 2 and abs(float(primary_pose[1])) > 1e-6:
        return f"v{int(variant_id)}_y_pos" if float(primary_pose[1]) >= 0.0 else f"v{int(variant_id)}_y_neg"
    return f"variant_{int(variant_id)}"


def validate_donor_strata_coverage(
    strata_by_seed: Mapping[int, str],
    interventions: Sequence[str],
) -> dict[str, int]:
    """Validates upfront before donor dispatch that `swap_same` has zero singletons and `swap_mismatch` has >=2 strata."""
    counts: dict[str, int] = {}
    for st in strata_by_seed.values():
        counts[str(st)] = counts.get(str(st), 0) + 1
    if "swap_same" in interventions:
        singletons = [
            f"seed={s} ({st})"
            for s, st in strata_by_seed.items()
            if counts.get(str(st), 0) < 2
        ]
        if singletons:
            raise ValueError(
                f"Causal intervention 'swap_same' blocked before dispatch: singleton causal_stratum episodes "
                f"lack a distinct-seed same-condition donor: {singletons[:8]} (strata_counts={counts})"
            )
    if "swap_mismatch" in interventions and len(counts) < 2:
        raise ValueError(
            f"Causal intervention 'swap_mismatch' blocked before dispatch: requires >=2 distinct causal_stratum "
            f"groups across evaluated seeds, got strata_counts={counts}"
        )
    return counts
