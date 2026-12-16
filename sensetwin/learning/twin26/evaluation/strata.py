"""Group episodes for matched causal interventions."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

_CANONICAL_STRATUM_ENTITY: dict[str, str] = {
    "3d_01_stack_blocks_three": "block_base",
    "3d_02_hang_pitcher": "mug",
    "3d_03_roofed_bookshelf": "target_book",
    "3d_04_cabinet_door_place": "block",
    "3d_05_white_rose_vase": "rose",
    "3d_06_bimanual_pen_capping": "body_black",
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

    Use the condition recorded by each expert. Fall back to the named entity and
    then the layout variant when the episode lacks condition metadata.
    """
    params = dict(ep_params or {})
    if task_id == "aud_05_bimanual_ukulele_tuning" and "offset" in params:
        return "pitch_sharp" if float(params["offset"]) >= 0.0 else "pitch_flat"
    if task_id == "aud_02_steel_bead_dosing":
        score = params.get("score", params)
        if isinstance(score, Mapping) and "target" in score:
            return f"beads_{int(score['target'])}"
    if task_id == "aud_04_coffee_grinding" and "drift" in params:
        return f"grinder_drift_{params['drift']}"
    if task_id == "omni_01_horizontal_screwdriver" and "condition" in params:
        return f"approach_{params['condition']}"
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

    if task_id == "3d_05_white_rose_vase" and primary_pose is not None and primary_pose.size >= 1:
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
