"""Drive independent angular textures from one measured power budget."""
from dataclasses import replace

import numpy as np

from ..core.constants import SR
from ..physics.angular_friction import excitation, surface, tangent
from .friction_geometry import tangential_force
from .statistical_friction_texture import source_seed, texture_window


def modal_source(plan, source):
    if source.rolling_power_w is None:
        return source
    angular = source.rolling_power_w + source.spin_power_w
    if not np.any(angular):
        return source
    return _driven_source(plan, source, angular)


def _driven_source(plan, source, angular):
    objects = [m for item in plan.groups for m in item.group.members]
    contact = surface(objects, source)
    force = tangential_force(source).copy()
    force[source.power_w <= angular] = 0.0
    for kind in ("rolling", "spin"):
        force += _modal_texture(contact, source, kind)
    return replace(source, tangential_force_world_n=force,
                   signed_traction_n=None)


def _modal_texture(contact, source, kind):
    power, speed, force = excitation(contact, source, kind)
    if not np.any(power):
        return np.zeros_like(source.normal)
    start = round((source.time_origin_s + source.sample_times_s[0]) * SR)
    seed = source_seed(source.source_id, source.segment_id, channel=kind)
    # Crossfade two stationary bands at the material traversal frequency.
    stop = start + len(speed)
    low = texture_window(seed, start, stop, 300.0)
    high = texture_window(seed, start, stop, 8500.0)
    weight = np.clip((contact.cutoff(speed) - 300) / 8200, 0, 1)
    texture = (1 - weight) * low + weight * high
    axis = tangent(source.normal)
    other = np.cross(source.normal, axis)
    # Both tangents participate even for an axis-aligned modal bank.
    orientation = (axis + other if kind == "rolling" else axis - other)
    return (texture * force / np.sqrt(2))[:, None] * orientation


def statistical_groups(objects, rows):
    """Partition dissipated work before the per-source ledger claims it."""
    if not any(row.angular_power_w for row in rows):
        yield rows
        return
    contact = surface(objects, rows[0])
    yield from _sliding_group(rows)
    for kind in ("rolling", "spin"):
        yield from _angular_group(contact, rows, kind)


def _sliding_group(rows):
    sliding = tuple(_sliding(row) for row in rows)
    if any(row.power_w for row in sliding):
        yield sliding


def _sliding(row):
    return replace(row, power_w=max(0.0, row.power_w - row.angular_power_w),
                   rolling_power_w=0.0, spin_power_w=0.0)


def _angular_group(contact, rows, kind):
    if any(getattr(row, kind + "_power_w") for row in rows):
        yield tuple(_angular_row(contact, row, kind) for row in rows)


def _angular_row(contact, row, kind):
    power, speed, force = excitation(contact, row, kind)
    return replace(
        _sliding(row), segment_id=f"{row.segment_id}:{kind}",
        slip_speed_m_s=speed, power_w=power,
        tangential_force_world_n=tuple(force * tangent(row.normal)),
        texture_cutoff_hz=float(contact.cutoff(speed)))
