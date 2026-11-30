"""Shared online/offline motion predicates; absent evidence fails closed."""


def motion_conditions(mode, v):
    result = {"valid": v.get("invalid", True) == 0}
    if mode == "spin":
        result.update(
            rotation=v.get("rotation_rad", 0) > 2.0,
            lifted=v.get("lifted", 0) > 0,
            withdrawn=v.get("height_m", 0) > 0.12,
        )
    elif mode == "collide":
        result.update(
            receiver=v.get("receiver_travel_m", 0) > 0.07,
            free=v.get("free", False),
            settled=v.get("speed_m_s", float("inf")) < 0.03,
        )
    elif mode == "roll":
        path = v.get("surface_path_m", 0)
        ratio = v.get("rolling_ratio", 0)
        result.update(
            travel=path > 0.08,
            rotation=v.get("rotation_rad", 0) > 1.5,
            roll_min=ratio > 0.5,
            roll_max=ratio < 2.0,
            free=v.get("free", False),
            withdrawn=v.get("withdrawn", False),
        )
    elif mode == "roll_ramp":
        result.update(
            lifted=v.get("lifted", 0) > 0,
            released=v.get("released", 0) > 0,
            rotation=v.get("rotation_rad", 0) > 1.0,
            downhill=v.get("y_m", 0) > 0.13,
            travel=v.get("surface_path_m", 0) > .08,
            roll_min=v.get("rolling_ratio", 0) > .5,
            roll_max=v.get("rolling_ratio", 0) < 2.,
            free=v.get("free", False),
        )
    else:
        result.update(
            released=v.get("released", 0) > 0,
            bounces=v.get("bounces", 0) >= 2,
            rebound=v.get("rebound_height_m", 0) > 0.008,
            free=v.get("free", False),
        )
    return result
