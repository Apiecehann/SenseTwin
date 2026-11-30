"""Shared deformation and unloading predicates for live and offline checks."""


def soft_conditions(mode, values):
    field, threshold = {
        "soft_compress": ("compression", 0.15),
        "sheet_crumple": ("compression", 0.15),
        "wipe": ("surface_path_m", 0.08),
        "sheet_rub": ("surface_path_m", 0.08),
        "soft_stretch": ("extension", 0.12),
        "soft_twist": ("twist_rad", 0.5),
        "sheet_fold": ("folded", 0.5),
        "sheet_drag": ("centroid_travel_m", 0.07),
        "latch": ("compression", 0.25),
        "peel": ("broken_fraction", 0.7),
        "tear": ("broken_fraction", 0.7),
    }[mode]
    result = {
        "valid": values.get("invalid", True) == 0,
        "deformed": values.get(field, 0) > threshold,
        "recovered": values.get("recovered", False),
    }
    if mode in ("wipe", "sheet_rub"):
        result["material_motion"] = values.get("peak_speed_m_s", 0) > 0.02
    return result
