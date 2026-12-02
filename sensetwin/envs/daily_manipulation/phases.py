"""Controller phase names shared by daily task execution and diagnostics."""

PHASES = tuple(
    [
        "approach",
        "descend",
        "close",
        "lift",
        "move",
        "transport",
        "place",
        "release",
        "retreat",
        "pickup",
        "lift_upright",
        "align_above",
        "insert",
        "withdraw",
        "release_withdraw",
    ]
    + [f"waypoint_{i}" for i in range(5)]
    + [f"hang_waypoint_{i}" for i in range(4)]
    + ["hang_load_rod", "hang_release", "hang_withdraw", "hang_grip_settle"]
    + [
        f"{i}_{phase}"
        for i in range(1, 6)
        for phase in (
            "orient",
            "approach",
            "descend",
            "close",
            "fold",
            "release",
            "retreat",
            "settle",
        )
    ]
)
