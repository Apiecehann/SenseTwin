"""Per-pair measured angular dissipation and relative motion."""
from dataclasses import dataclass

import math


@dataclass(frozen=True, kw_only=True)
class AngularMotion:
    rolling_power_w: float = 0.0
    spin_power_w: float = 0.0
    rolling_speed_rad_s: float = 0.0
    spin_speed_rad_s: float = 0.0

    @property
    def angular_power_w(self):
        return self.rolling_power_w + self.spin_power_w


ANGULAR = tuple(AngularMotion.__annotations__)


def angular_fields(row):
    return {name: getattr(row, name, 0.0) for name in ANGULAR}


def angular_tracks(rows):
    return {name: tuple(getattr(row, name) for row in rows)
            for name in ANGULAR}


def check_motion(row):
    if not all(0.0 <= v < math.inf for v in angular_fields(row).values()):
        raise ValueError("Invalid measured angular friction")
    if row.angular_power_w > row.power_w + 1.e-12:
        raise ValueError("Angular power exceeds measured pair power")


def validate_power(row):
    check_motion(row)
    _validate_power_evidence(row.power_evidence)
    if row.power_evidence == "interval_integrated":
        _validate_integrated_power(row)
        return
    traction = math.sqrt(sum(value * value
                             for value in row.tangential_force_world_n))
    work = traction * row.slip_speed_m_s
    sliding = row.power_w - row.angular_power_w
    if sliding > 0.0 and not math.isclose(
            sliding, work, rel_tol=1.e-3, abs_tol=1.e-12):
        raise ValueError(
            "Friction power must equal tangential force times slip")


def _validate_power_evidence(marker):
    if marker not in ("point", "interval_integrated"):
        raise ValueError("Unknown friction power evidence marker")

def _validate_integrated_power(row):
    if row.power_w <= row.angular_power_w + 1.e-12:
        return
    traction = math.sqrt(sum(value * value
                             for value in row.tangential_force_world_n))
    if traction <= 0.0 or row.slip_speed_m_s <= 0.0:
        raise ValueError(
            "Integrated friction power requires traction and slip")
