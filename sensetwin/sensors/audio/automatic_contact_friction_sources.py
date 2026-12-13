"""Project automatic-contact friction rows into immutable core sources."""


def continuous_friction_sources(rows):
    """Group causal rows by canonical pair and lifecycle segment."""
    groups = {}
    for row in rows:
        groups.setdefault((row.source_id, row.segment_id), []).append(row)
    return tuple(_continuous_source(group)
                 for _, group in sorted(groups.items())
                 if any(row.power_w > 1.0e-12 for row in group))


def _continuous_source(group):
    from .pbr_engine.core.friction_source import ContinuousFrictionSource
    group = sorted(group, key=lambda row: row.sample_time_s)
    first = group[0]
    return ContinuousFrictionSource(
        source_id=first.source_id, member_a=first.port_a.partition(".")[0],
        port_a=first.port_a, member_b=first.port_b.partition(".")[0],
        port_b=first.port_b, start_s=min(row.start_s for row in group),
        end_s=max(row.end_s for row in group), n_samples=len(group),
        sample_times_s=tuple(row.sample_time_s for row in group),
        normal=tuple(row.normal_world for row in group),
        normal_load_n=tuple(row.normal_load_n for row in group),
        slip_speed_m_s=tuple(row.slip_speed_m_s for row in group),
        power_w=tuple(row.power_w for row in group),
        material_a=first.material_a, material_b=first.material_b,
        segment_id=first.segment_id, provenance="automatic_measured",
        tangential_force_world_n=tuple(row.tangential_force_world_n
                                       for row in group),
        position_world_m=tuple(row.position_world_m for row in group),
        member_a_poses_xyzw=tuple(row.member_a_poses_xyzw for row in group),
        member_b_poses_xyzw=tuple(row.member_b_poses_xyzw for row in group),
        member_pose_frame="group")
