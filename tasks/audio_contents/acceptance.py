"""Measured content motion, shared by live and recorded-state evaluation."""


def contents_conditions(mode, values):
    result = {
        "valid": values.get("invalid", True) == 0,
        "stopped": values.get("stopped", False),
    }
    if mode in ("pour", "fill", "granular_pour"):
        result.update(
            lifted=values.get("lifted", 0) > 0,
            transferred=values.get("received_fraction", 0) > 0.3,
        )
    elif mode == "stir":
        result.update(
            stirred=values.get("immersed_moving_ticks", 0) > 60,
            contained=values.get("received_fraction", 0) > 0.7,
        )
    else:
        result.update(
            lifted=values.get("lifted", 0) > 0,
            motion=values.get("relative_motion_m", 0) > 0.008,
            speed=values.get("relative_speed_m_s", 0) > 0.08,
            travel=values.get("vessel_travel_m", 0) > 0.25,
            reversals=values.get("vessel_reversals", 0) >= 4,
            contained=values.get("retained_fraction", 0) > 0.7,
        )
    return result


class ReversalCounter:
    """Count completed strokes, rejecting stationary jitter and one-way travel."""

    def __init__(self, position, stroke=0.025):
        self.extreme = float(position)
        self.stroke = stroke
        self.direction = 0
        self.count = 0

    def update(self, position):
        position = float(position)
        delta = position - self.extreme
        if self.direction == 0:
            if abs(delta) >= self.stroke:
                self.direction = 1 if delta > 0 else -1
                self.extreme = position
        elif delta * self.direction > 0:
            self.extreme = position
        elif delta * self.direction <= -self.stroke:
            self.count += 1
            self.direction *= -1
            self.extreme = position
        return self.count
