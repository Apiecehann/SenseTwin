"""Map solved Newton substeps to dissipated work for a Bench pair."""

from __future__ import annotations

from dataclasses import dataclass

from .audio_contact_geometry import _contact_endpoints


@dataclass(frozen=True)
class ContactWork:
    """Dissipation during one solver substep, with load-weighted speeds."""

    time_s: float
    dt_s: float
    pair_id: str
    position_m: tuple[float, float, float]
    friction_work_j: float
    rolling_work_j: float
    spin_work_j: float
    slip_speed_m_s: float
    rolling_speed_rad_s: float
    spin_speed_rad_s: float
    surfaces: tuple = ()


def append_work(observer, episodes, arrays, dt):
    """Combine collider rows by task pair within each solver substep."""
    groups = _group_pairs(observer.specs, arrays)
    for (world, index, name), rows in sorted(groups.items()):
        start = episodes[world].context.time_s + index * dt
        record = _record(arrays, rows, start, dt, name)
        if record is not None:
            observer.friction[world].append(record)


def _group_pairs(specs, arrays):
    groups = {}
    for i, impulse in enumerate(arrays["normal_impulse_ns"]):
        if impulse > 0:
            _group_row(groups, specs, arrays, i)
    return groups


def _group_row(groups, specs, arrays, i):
    a, b = arrays["shape0"][i], arrays["shape1"][i]
    world = int(arrays["world"][i])
    index = int(arrays["substep_index"][i])
    for name, endpoints in specs.items():
        if _contact_endpoints(a, b, *endpoints) is not None:
            groups.setdefault((world, index, name), []).append(i)


def _record(arrays, rows, start, dt, name):
    work = tuple(float(arrays[key][rows].sum(dtype=float)) for key in (
        "friction_work_j", "rolling_work_j", "spin_work_j",
    ))
    if not any(work):
        return None
    weights = arrays["normal_impulse_ns"][rows].astype(float)
    weights /= weights.sum()
    point = weights @ arrays["midpoint_world_m"][rows]
    speeds = tuple(float(weights @ arrays[key][rows]) for key in (
        "slip_speed_m_s", "rolling_speed_rad_s", "spin_speed_rad_s",
    ))
    return ContactWork(start, dt, name, tuple(point), *work, *speeds)
