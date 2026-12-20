"""Convert integrated contact measures to interval intensities."""
from .pbr_engine.core.friction_motion import ANGULAR


def motion(row, dt, occupied=True):
    if not occupied:
        return {}
    return dict(
        rolling_power_w=row.rolling_work_j / dt,
        spin_power_w=row.spin_work_j / dt,
        rolling_speed_rad_s=row.rolling_speed_rad_s,
        spin_speed_rad_s=row.spin_speed_rad_s)


def angular_total(values):
    return values.get("rolling_power_w", 0.0) + values.get("spin_power_w", 0.0)


def block_motion(group, duration):
    return {key: sum(getattr(row, key) * (row.end_s - row.start_s)
                     for row in group) / duration for key in ANGULAR}


def slip_row(row, epsilon):
    """Apply the slip threshold only to sliding excitation."""
    from dataclasses import replace

    if not row.occupied or row.slip_speed_m_s > epsilon:
        return row
    return replace(row, power_w=row.angular_power_w, slip_speed_m_s=0.0)


def measurements(row, duration, occupied):
    """Convert capture-integrated friction evidence to interval intensity."""
    if not occupied:
        return 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)
    raw, normal = row.tangential_impulse_ns, row.normal_world
    axial = sum(value * axis for value, axis in zip(raw, normal))
    tangent = tuple((value - axial * axis) / duration
                    for value, axis in zip(raw, normal))
    return (row.normal_impulse_ns / duration,
            row.slip_speed_m_s,
            row.friction_work_j / duration, tangent)
