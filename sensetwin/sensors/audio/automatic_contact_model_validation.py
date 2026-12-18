"""Value validation shared by automatic-contact evidence records."""
from __future__ import annotations

import math


def point(value, name: str):
    return _finite_vector(value, name, 3)


def quaternion(value):
    result = _finite_vector(value, "quaternion", 4)
    if abs(math.sqrt(sum(item * item for item in result)) - 1) > 1.0e-6:
        raise ValueError("quaternion must be unit length")
    return result


def _finite_vector(value, name, length):
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} needs {length} finite numbers") from error
    if (len(result) != length
            or not all(math.isfinite(item) for item in result)):
        raise ValueError(f"{name} needs {length} finite numbers")
    return result


def identifier(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def positive(value, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def nonnegative(value, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"summary {name} must be an integer")


def unit_vector(value, name="summary normal"):
    result = _finite_vector(value, name, 3)
    norm = math.hypot(*result)
    if abs(norm - 1.0) > 1.0e-6:
        raise ValueError(
            f"{name} must be unit length; got norm {norm:.9g} "
            f"for {result!r}")


def summary_integers(summary, names):
    for name in names:
        integer(getattr(summary, name), name)


def summary_order(summary):
    if summary.world < 0:
        raise ValueError("summary world must be nonnegative")
    if summary.shape0 >= summary.shape1:
        raise ValueError("summary shapes must be canonical and distinct")


def packed_bits_value(summary):
    bits = summary.occupancy_packed_bits
    integer(bits, "packed occupancy")
    if bits < 0:
        raise ValueError("summary packed occupancy must be nonnegative bits")
    if bits.bit_length() > summary.substep_count:
        raise ValueError("summary packed occupancy exceeds substep count")


def packed_counts(summary, occupied):
    if len(occupied) != summary.occupied_substeps:
        raise ValueError("summary packed occupancy count disagrees")
    if occupied and (occupied[0] != summary.first_occupied_substep
                     or occupied[-1] != summary.last_occupied_substep):
        raise ValueError("summary packed occupancy ordering disagrees")


def summary_clock(summary):
    names = ("substep_count", "occupied_substeps",
             "first_occupied_substep", "last_occupied_substep",
             "longest_absent_substeps")
    summary_integers(summary, names)
    count, occupied = summary.substep_count, summary.occupied_substeps
    if count <= 0 or not 0 <= occupied <= count:
        raise ValueError("summary substep occupancy is invalid")
    if occupied == 0:
        _empty_occupancy(summary)
        return
    _occupied_occupancy(summary)
    _absence_bound(summary)


def _empty_occupancy(summary):
    if (summary.first_occupied_substep != -1
            or summary.last_occupied_substep != -1
            or summary.longest_absent_substeps != summary.substep_count):
        raise ValueError("empty summary occupancy is invalid")


def _occupied_occupancy(summary):
    first, last = (summary.first_occupied_substep,
                   summary.last_occupied_substep)
    if not 0 <= first <= last < summary.substep_count:
        raise ValueError("summary occupied substep ordering is invalid")
    if last > first and summary.occupied_substeps < 2:
        raise ValueError("summary occupied substep count is invalid")


def _absence_bound(summary):
    first, last = (summary.first_occupied_substep,
                   summary.last_occupied_substep)
    leading, trailing = first, summary.substep_count - last - 1
    internal = last - first + 1 - summary.occupied_substeps
    minimum = max(leading, trailing, int(internal > 0))
    maximum = max(leading, trailing, internal)
    if not minimum <= summary.longest_absent_substeps <= maximum:
        raise ValueError("summary absence bound is invalid")


def summary_measures(summary):
    summary_vectors(summary)
    summary_scalars(summary)
    if not math.isfinite(summary.first_closing_speed_m_s):
        raise ValueError("summary closing speed must be finite")


def summary_vectors(summary):
    for name in ("tangential_impulse_ns", "first_midpoint_world_m",
                 "first_normal_a_to_b"):
        point(getattr(summary, name), f"summary {name}")
    unit_vector(summary.first_normal_a_to_b, "summary first_normal_a_to_b")


def summary_scalars(summary):
    from .automatic_contact_measures import measures

    for name, value in measures(summary).items():
        nonnegative(value, f"summary {name}")
    _required_scalars(summary)


def _required_scalars(summary):
    for name in ("normal_impulse_ns", "friction_work_j", "slip_distance_m"):
        nonnegative(getattr(summary, name), f"summary {name}")


def summary_identity(summary):
    summary_integers(summary, ("world", "shape0", "shape1"))
    summary_order(summary)


def packed_occupancy(summary):
    packed_bits_value(summary)
    occupied = [index for index in range(summary.substep_count)
                if summary.occupancy_packed_bits & (1 << index)]
    packed_counts(summary, occupied)


def impact_identity(run):
    summary_integers(run, (
        "sample_index", "world", "shape0", "shape1",
        "first_positive_substep", "peak_substep_index"))
    summary_order(run)
    if min(run.sample_index, run.first_positive_substep) < 0:
        raise ValueError("impact run indices must be nonnegative")
    if run.peak_substep_index < run.first_positive_substep:
        raise ValueError("impact peak precedes first positive substep")


def impact_measures(run):
    point(run.midpoint_world_m, "impact midpoint")
    unit_vector(run.normal_a_to_b, "impact normal_a_to_b")
    positive(run.first_positive_normal_impulse_ns,
             "impact first positive impulse")
    positive(run.peak_substep_normal_impulse_ns, "impact peak impulse")
    positive(run.rise_normal_impulse_ns, "impact rise impulse")
    positive(run.peak_normal_force_n, "impact peak normal force")
    if run.rise_normal_impulse_ns + 1.0e-6 < (
            run.first_positive_normal_impulse_ns):
        raise ValueError("impact rise impulse is below first impulse")
    if run.peak_substep_normal_impulse_ns + 1.0e-6 < (
            run.first_positive_normal_impulse_ns):
        raise ValueError("impact peak impulse is below first impulse")
    nonnegative(run.first_positive_closing_speed_m_s,
                "impact closing speed")
    nonnegative(run.first_positive_relative_normal_speed_m_s,
                "impact relative normal speed")
    nonnegative(run.substep_time_s, "impact substep time")
    point(run.post_peak_relative_velocity_m_s,
          "impact post-peak relative velocity")
    point(run.post_peak_relative_angular_velocity_rad_s,
          "impact post-peak relative angular velocity")


def span_identity(span):
    if span.kind not in ("hold", "support"):
        raise ValueError("automatic span kind must be hold or support")
    identifier(span.port_a, "port_a")
    _span_second_port(span)


def _span_second_port(span):
    if span.kind == "hold":
        identifier(span.port_b, "port_b")
    elif span.port_b != "":
        raise ValueError("support spans have no port_b")
