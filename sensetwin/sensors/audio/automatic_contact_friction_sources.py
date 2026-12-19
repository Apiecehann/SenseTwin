"""Project automatic-contact friction rows into immutable core sources."""
from copy import copy
from dataclasses import replace
import math

from .automatic_contact_friction_motion import angular_total, motion, slip_row
from .pbr_engine.core.friction_motion import angular_tracks
from .automatic_contact_substep_friction import substep_source_options


def continuous_friction_sources(rows):
    """Group causal rows by canonical pair and lifecycle segment."""
    groups = {}
    for row in rows:
        groups.setdefault((row.source_id, row.segment_id), []).append(row)
    return tuple(_continuous_source(group)
                 for _, group in sorted(groups.items())
                    if any(row.power_w > 1.0e-12 for row in group))
def localize_continuous_friction_sources(sources, offset):
    """Translate absolute episode times into one local observation window."""
    if not math.isfinite(offset):
        raise ValueError("Friction window offset must be finite")
    localized = tuple(copy(s) for s in sources if s.end_s > offset)
    for local in localized:
        start = max(offset, local.start_s) - offset
        object.__setattr__(local, "start_s", start)
        object.__setattr__(local, "end_s", local.end_s - offset)
        object.__setattr__(local, "sample_times_s",
                           tuple(t - offset for t in local.sample_times_s))
        object.__setattr__(local, "time_origin_s", offset)
    return localized
def _continuous_source(group):
    from .pbr_engine.core.friction_source import ContinuousFrictionSource
    group = sorted(group, key=lambda row: row.sample_time_s)
    first = group[0]
    options = substep_source_options(group)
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
        segment_id=first.segment_id,
        tangential_force_world_n=tuple(row.tangential_force_world_n
                                       for row in group),
        position_world_m=tuple(row.position_world_m for row in group),
        member_a_poses_xyzw=tuple(row.member_a_poses_xyzw for row in group),
        member_b_poses_xyzw=tuple(row.member_b_poses_xyzw for row in group),
        member_pose_frame="group", **angular_tracks(group), **options)

def split_friction_rows(rows, track, boundaries, active):
    """Split rows without using any boundary from a later control capture."""
    pending = list(boundaries)
    result = []
    for index, row in enumerate(rows):
        result.extend(_split_row(row, track, pending, active or index > 0))
    return result


def _split_row(row, track, pending, split_start):
    _boundary_segment(track, pending, row.start_s, split_start)
    result, start = [], row.start_s
    for cut in _internal_cuts(row, pending):
        result.append(_segment_row(row, start, cut, track.segment))
        track.segment += 1
        start = cut
    result.append(_segment_row(row, start, row.end_s, track.segment))
    return result


def _boundary_segment(track, pending, start, split_start):
    while pending and pending[0] <= start + 1.0e-12:
        pending.pop(0)
        if split_start:
            track.segment += 1


def _internal_cuts(row, pending):
    cuts = []
    while pending and pending[0] < row.end_s - 1.0e-12:
        cut = pending.pop(0)
        if cut > row.start_s + 1.0e-12:
            cuts.append(cut)
    return cuts


def _segment_row(row, start, end, segment):
    return replace(row, start_s=start, end_s=end,
                   segment_id=f"{row.source_id}:segment:{segment}")


def segment_change(track, row, policy):
    """Detect port/group-state or frozen-pose graph changes."""
    if track.state not in ("candidate", "sustained"):
        return False
    if track.last_row is not None and track.last_row.key != row.key:
        return True
    return track.frozen_row is not None and drifted(
        track.frozen_row, row, policy)


def drifted(first, second, policy):
    """Compare pose and contact geometry at one capture boundary."""
    rotation = max(pose_angle(first, second, 0), pose_angle(first, second, 1))
    normal = vector_angle(first.normal_world, second.normal_world)
    return (rotation > math.radians(policy.graph_rotation_drift_deg)
            or normal > math.radians(policy.graph_normal_drift_deg)
            or position_drift(first, second) > position_limit(policy))


def pose_angle(first, second, index):
    """Return one member's relative rotation angle in radians."""
    a = first.member_a_poses_xyzw[3:] if index == 0 else (
        first.member_b_poses_xyzw[3:])
    b = second.member_a_poses_xyzw[3:] if index == 0 else (
        second.member_b_poses_xyzw[3:])
    return 2.0 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b)))))


def vector_angle(first, second):
    """Return the unsigned angle between two unit directions."""
    return math.acos(min(1.0, abs(sum(x * y for x, y in zip(first, second)))))


def position_drift(first, second):
    """Return the largest member-pose or contact-position displacement."""
    contact = math.dist(first.position_world_m, second.position_world_m)
    poses = max(math.dist(first.member_a_poses_xyzw[:3],
                          second.member_a_poses_xyzw[:3]),
                math.dist(first.member_b_poses_xyzw[:3],
                          second.member_b_poses_xyzw[:3]))
    return max(contact, poses)


def position_limit(policy):
    """Resolve configured displacement or the capture-radius default."""
    if policy.graph_position_drift_m is not None:
        return policy.graph_position_drift_m
    return max(2.0 * policy.capture_radius_m, 0.001)


def friction_row(row, start, end, occupied, segment):
    """Create one immutable row with capture-integrated measurements."""
    from .automatic_contact_acoustics import AutomaticContactFrictionSource
    load, slip, power, tangent = measurements(
        row, row.occupied_duration_s, occupied)
    angular = motion(row, row.occupied_duration_s, occupied)
    power += angular_total(angular)
    return AutomaticContactFrictionSource(
        row.source_id, f"{row.source_id}:segment:{segment}", row.world,
        row.shape_pairs[0][0], row.shape_pairs[0][1],
        row.port_a, row.port_b, start, end, start, power, tangent,
        slip, row.slip_distance_m if occupied else 0.0,
        row.position_world_m, row.normal_world, load,
        row.material_a, row.material_b, occupied,
        row.member_a_poses_xyzw, row.member_b_poses_xyzw,
        shape_pairs=row.shape_pairs, **angular)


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


def capture_rows(track, row, release):
    """Emit occupied runs and zero-power gaps up to a causal release."""
    rows, previous = [], None
    for start, end in occupied_runs(row):
        previous, reached = _capture_run(
            rows, track, row, previous, start, end, release)
        if reached:
            break
    return rows
def _capture_run(rows, track, row, previous, start, end, release):
    if not _run_allowed(start, release):
        return previous, False
    previous = _append_run(rows, track, row, previous, start, end, release)
    return previous, _run_reached(end, release)
def _run_allowed(start, release):
    return release is None or start < release
def _run_reached(end, release):
    return release is not None and end >= release
def _append_run(rows, track, row, previous, start, end, release):
    if previous is not None and start > previous + 1.0e-12:
        rows.append(friction_row(row, previous, start, False, track.segment))
    stop = release if release is not None else end
    rows.append(friction_row(row, start, min(end, stop), True, track.segment))
    return min(end, stop)


def occupied_runs(row):
    """Return exact occupied intervals from the mandatory occupancy mask."""
    return tuple(run_time(row, index) for index in run_starts(row))


def run_starts(row):
    """Find the first substep of each occupied run."""
    indices = [index for index in range(row.first_offset, row.last_offset + 1)
               if row.occupancy.mask & (1 << index)]
    return tuple(index for index in indices
                 if index == row.first_offset or not (
                     row.occupancy.mask & (1 << (index - 1))))


def run_time(row, index):
    """Map one occupied substep run to capture time."""
    start = row.start_s + index * row.occupancy.substep_dt
    return start, start + run_length(row, index) * row.occupancy.substep_dt


def run_length(row, index):
    """Count consecutive occupied substeps beginning at index."""
    length = 0
    while index <= row.last_offset and row.occupancy.mask & (1 << index):
        length += 1
        index += 1
    return length


def prefix_rows(rows, track, row, active):
    """Retain a causal leading gap for an already active pair."""
    if not (active and row.first_offset > 0 and track.start_s is not None
            and row.first_contact_s > row.start_s):
        return rows
    rows.insert(0, friction_row(row, row.start_s, row.first_contact_s, False,
                                track.segment))
    return rows


def trailing_rows(track, row, batch, policy, release=None):
    """Append the causal absent tail after the last occupied run."""
    absent = trailing_s(row)
    if release is None and absent <= 1.0e-12:
        return ()
    end, released = trailing_release(track, batch, policy, absent, release)
    return tail_row(track, row, end, released)


def trailing_s(row):
    """Return the unoccupied suffix duration in the current capture."""
    return (row.substep_count - row.last_offset - 1) * row.occupancy.substep_dt


def trailing_release(track, batch, policy, absent, release):
    """Resolve a known release or accumulate a trailing absence timer."""
    if release is not None:
        track.state = "released"
        return release, True
    release = release_time(track, batch, policy, absent)
    if release is None:
        track.absent_s = absent
        return batch.time_s, False
    track.release_s = release
    track.state = "released"
    return release, True


def tail_row(track, row, end, released):
    """Emit zero excitation from last occupancy to the release boundary."""
    if released:
        track.state = "released"
        track.release_s = end
    if end <= track.last_occupied_s + 1.0e-12:
        return ()
    return (friction_row(row, track.last_occupied_s, end, False,
                         track.segment),)


def release_time(track, batch, policy, absent=None):
    """Accumulate absence independently of normal-load state."""
    if track.last_occupied_s is None:
        return None
    track.absent_s += _absence_delta(absent, batch.duration_s)
    separation = float(getattr(policy, "macro_separation_s", 0.02))
    if track.absent_s + 1.0e-12 < separation:
        return None
    return min(batch.time_s, track.last_occupied_s + separation)
def _absence_delta(absent, duration):
    return duration if absent is None else absent


def zero_rows(track, start, end):
    """Retain last geometry with zero excitation over a whole-capture gap."""
    if end is None or end <= start + 1.0e-12 or track.last_row is None:
        return ()
    return (friction_row(track.last_row, start, end, False, track.segment),)
