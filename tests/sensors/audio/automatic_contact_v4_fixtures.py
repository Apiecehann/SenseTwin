"""Synthetic current pair evidence and acoustic scenes."""
from dataclasses import replace
from types import SimpleNamespace

from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObject
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, policy, registry,
)


def member(name):
    return GroupObject(name, member_spec(), mass_kg=0.2)


def member_spec():
    return AssemblySpec((member_element(),), (), contact_ports=("face.p",),
                        support_ports=("face.p",))


def member_element():
    port = PortSpec("p", "point", radius_m=0.01)
    return ElementSpec("face", "solid", "hardwood", (0.1, 0.1, 0.1),
                       ports=(port,))


def derive(captures, *, settings=None, reg=None, scene=None):
    return derive_independent_automatic_contact_acoustics(
        default_scene(scene), captures, default_registry(reg),
        default_settings(settings), motion_initialized=True,
        return_strikes=True)


def default_scene(scene):
    return (member("A"), member("B")) if scene is None else scene


def default_registry(reg):
    return registry() if reg is None else reg


def default_settings(settings):
    return policy() if settings is None else settings


def measured(mask, *, impulse=0.02, shapes=(0, 1), speed=1.0,
             midpoint=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), count=None):
    count, indices, longest = occupancy_measurements(mask, count)
    return PairAcousticSummary(
        0, *shapes, count, len(indices), indices[0], indices[-1],
        longest, impulse, (0.0, 0.0, 0.0), 0.0, 0.0,
        speed, midpoint, normal, occupancy_packed_bits=mask,
        rolling_work_j=0.0, spin_work_j=0.0, slip_speed_m_s=0.0,
        rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0)


def occupancy_measurements(mask, count):
    count = mask.bit_length() if count is None else count
    indices = tuple(index for index in range(count) if mask & (1 << index))
    return count, indices, longest_absence(mask, count)


def longest_absence(mask, count):
    longest = current = 0
    for index in range(count):
        current = 0 if mask & (1 << index) else current + 1
        longest = max(longest, current)
    return longest


def _chosen(value, default):
    return default if value is None else value


def run(summary, *, first=None, impulse=None, speed=None, peak=None,
        peak_index=None, midpoint=None, normal=None, sample_index=None,
        sequence=None, rise=None, peak_force=None, duration=DT):
    first = _chosen(first, summary.first_occupied_substep)
    impulse = _chosen(impulse, summary.normal_impulse_ns)
    peak = _chosen(peak, summary.normal_impulse_ns)
    if peak_force is None:
        peak = max(peak, 20.0 * duration / summary.substep_count)
    values = dict(
        sample_index=summary.world, world=summary.world,
        shape0=summary.shape0, shape1=summary.shape1,
        first_positive_substep=first,
        first_positive_normal_impulse_ns=impulse,
        first_positive_closing_speed_m_s=summary.first_closing_speed_m_s,
        midpoint_world_m=summary.first_midpoint_world_m,
        normal_a_to_b=summary.first_normal_a_to_b,
        peak_substep_normal_impulse_ns=peak,
        peak_substep_index=_chosen(peak_index, first),
        rise_normal_impulse_ns=_chosen(rise, impulse),
        peak_normal_force_n=_chosen(peak_force, 20.0),
        post_peak_relative_velocity_m_s=tuple(summary.first_normal_a_to_b),
        post_peak_relative_angular_velocity_rad_s=(0.0, 0.0, 0.0),
        substep_time_s=0.0, first_positive_relative_normal_speed_m_s=1.0)
    values.update(provided(
        sample_index=sample_index, first_positive_substep=first,
        first_positive_normal_impulse_ns=impulse,
        first_positive_closing_speed_m_s=speed,
        peak_substep_normal_impulse_ns=peak, peak_substep_index=peak_index,
        midpoint_world_m=midpoint, normal_a_to_b=normal,
        rise_normal_impulse_ns=rise))
    return SimpleNamespace(**values)


def provided(**values):
    return {name: value for name, value in values.items() if value is not None}


def capture(index, *pairs, duration=DT, member_motion=None):
    item = batch(index, time_s=(index + 1) * duration, duration=duration)
    summaries, runs = [], []
    for summary, witnesses in pairs:
        summaries.append(summary)
        runs.extend(SimpleNamespace(**{
            **vars(witness), "sample_index": item.sample_index,
            **_fixture_peak(witness, duration, summary.substep_count)})
                    for witness in witnesses)
    item.pair_summaries = tuple(summaries)
    item.pair_impact_runs = tuple(runs)
    item.member_motion = (legacy_motion(summaries, duration)
                          if member_motion is None else member_motion)
    return item


def _fixture_peak(witness, duration, substeps):
    if witness.peak_normal_force_n != 20.0:
        return {"peak_substep_normal_impulse_ns":
                witness.peak_substep_normal_impulse_ns}
    needed = 20.0 * duration / substeps
    peak = max(needed, witness.first_positive_normal_impulse_ns,
               witness.rise_normal_impulse_ns)
    return {"peak_substep_normal_impulse_ns": peak,
            "peak_normal_force_n": peak * substeps / duration}


def legacy_motion(summaries, duration=DT):
    """Synthetic v4 adapter evidence, never used by v5 motion tests."""
    moving = any(item.first_closing_speed_m_s > 0.0 for item in summaries)
    impulse = sum(item.normal_impulse_ns for item in summaries)
    delta = impulse / 0.2 if moving else 0.0
    representative = max(summaries, key=lambda item: item.normal_impulse_ns,
                         default=None)
    if (representative is not None
            and representative.first_normal_a_to_b[2] < 0):
        delta = -delta
    members = tuple(motion_member(name, delta)
                    for name in ("A", "B", "C", "D"))
    return {"time_s": 0.0, "source": "synthetic_v4", "members": members}


def motion_member(name, delta, *, omega=0.0, source="measured"):
    sign = 1.0 if name in ("A", "C") else -1.0
    return {"member_id": name, "start_v_m_s": (0.0, 0.0, 0.0),
            "end_v_m_s": (sign * delta / 2.0, 0.0, -sign * delta / 2.0),
            "start_omega_rad_s": (0.0, 0.0, 0.0),
            "end_omega_rad_s": (0.0, 0.0, omega),
            "max_delta_v_m_s": abs(delta) / 2.0,
            "max_delta_omega_rad_s": abs(omega),
            "time_s": 0.0, "source": source}


def one(summary, *runs, duration=DT):
    return capture(0, (summary, runs), duration=duration)


def extra_registry():
    base = registry()
    return replace(base, shape_members={**base.shape_members, 4: "A"})
