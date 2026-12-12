"""Independent measured impact and bilateral friction from pair summaries."""
from dataclasses import dataclass, field, replace
from .automatic_contact_acoustics_mapping import (
    continuous_friction_sources, map_summary_batch, material_hints,
    merge_automatic_contact_events, split_friction_rows,
)
from .automatic_contact_world import world_batch
from .pbr_engine.core.contact_record import ContactRecord
from .pbr_engine.core.observation import DiscreteStrikeEvent
Vector = tuple[float, ...]
@dataclass(frozen=True)
class AutomaticContactFrictionSource:
    source_id: str; segment_id: str; world: int; shape0: int; shape1: int
    port_a: str; port_b: str; start_s: float; end_s: float
    sample_time_s: float; power_w: float; tangential_force_world_n: Vector
    slip_speed_m_s: float; slip_distance_m: float; position_world_m: Vector
    normal_world: Vector; normal_load_n: float; material_a: str
    material_b: str; occupied: bool; member_a_poses_xyzw: Vector
    member_b_poses_xyzw: Vector
@dataclass(frozen=True)
class AutomaticContactSustainedPair:
    source_id: str; port_a: str; port_b: str; start_s: float
    end_s: float
@dataclass(frozen=True)
class AutomaticContactAcoustics:
    strikes: tuple[DiscreteStrikeEvent, ...] = ()
    friction_sources: tuple[AutomaticContactFrictionSource, ...] = ()
    sustained_pairs: tuple[AutomaticContactSustainedPair, ...] = ()
    diagnostics: dict = field(default_factory=dict)
@dataclass
class _Track:
    source_id: str; state: str = "separated"; segment: int = 0
    absent_s: float = 0.0; candidate_loaded: bool = False
    last_occupied_s: float | None = None; last_row: object | None = None
    start_s: float | None = None; release_s: float | None = None
def derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, world: int = 0):
    captures = _captures(batches, world)
    diagnostics = {"unresolved_shapes": [], "ignored_contacts": [],
                   "unsupported_contacts": [], "generated_strikes": 0,
                   "friction_rows": 0, "suppressed_events": [],
                   "replaced_events": [], "ambiguous_events": []}
    tracks, strikes, rows, sustained = {}, [], [], []
    for batch in captures:
        sticky = _sticky_rows(tracks)
        mapping = map_summary_batch(batch, objects, registry, policy,
                                    sticky=sticky)
        _merge_diagnostics(diagnostics, mapping)
        mapped = _material_rows(mapping.rows, objects)
        boundaries = _boundaries(tracks, mapped, batch, policy)
        _absent_tracks(tracks, mapped, batch, policy, rows, sustained)
        for key in sorted(mapped):
            track = tracks.setdefault(key, _Track(mapped[key].source_id))
            _advance_pair(track, mapped[key], batch, policy, strikes,
                          rows, sustained, boundaries)
    return _acoustics(captures, tracks, strikes, rows, sustained, diagnostics)
def _captures(batches, world):
    captures = tuple(sorted((world_batch(batch, world) for batch in batches),
                            key=lambda batch: batch.time_s))
    present = any(getattr(item, "pair_summaries", ()) for item in captures)
    return captures if present else ()
def _sticky_rows(tracks):
    return {pair: track.last_row for track in tracks.values()
            if track.state in ("candidate", "sustained")
            and track.last_row is not None
            for pair in track.last_row.shape_pairs}
def _merge_diagnostics(diagnostics, mapping):
    for name in ("unresolved_shapes", "ignored_contacts",
                 "unsupported_contacts"):
        diagnostics[name] = sorted(set(
            diagnostics[name] + list(getattr(mapping, name))))
def _material_rows(rows, objects):
    mapped = {}
    for row in rows:
        a, b = material_hints(objects, row.port_a, row.port_b)
        mapped[row.key] = replace(row, material_a=a, material_b=b)
    return mapped
def _acoustics(captures, tracks, strikes, rows, sustained, diagnostics):
    end = max((item.time_s for item in captures), default=0.0)
    for track in tracks.values():
        if track.state == "sustained" and track.start_s is not None:
            sustained.append(AutomaticContactSustainedPair(
                track.source_id, track.last_row.port_a, track.last_row.port_b,
                track.start_s, max(end, track.start_s + 1.0e-12)))
    diagnostics["generated_strikes"] = len(strikes)
    diagnostics["friction_rows"] = len(rows)
    return AutomaticContactAcoustics(
        tuple(sorted(strikes, key=lambda event: (
            event.time_s, event.contact.port_a,
            event.contact.port_b))), tuple(rows),
        tuple(sorted(sustained, key=lambda span: (
            span.start_s, span.end_s, span.port_a, span.port_b))), diagnostics)
def _advance_pair(track, row, batch, policy, strikes, rows, spans, bounds):
    active = track.state in ("candidate", "sustained")
    event = _present(track, row, batch, policy)
    if event is not None:
        strikes.append(event)
    current = _friction_rows(track, row, batch, policy, active)
    rows.extend(split_friction_rows(current, track, bounds, active))
    if track.state == "released" and active:
        _remember_span(track, row, spans, track.release_s)
def _boundaries(tracks, mapped, batch, policy):
    times = [row.first_contact_s for key, row in mapped.items()
             if key not in tracks or tracks[key].state in ("separated",
                                                           "released")]
    times.extend(_promotion_boundaries(tracks, mapped, policy))
    times.extend(_release_boundaries(tracks, mapped, batch, policy))
    return tuple(sorted(set(times)))
def _promotion_boundaries(tracks, mapped, policy):
    return [row.first_contact_s for key, row in mapped.items()
            if key in tracks and _promotes(tracks[key], row, policy)]
def _promotes(track, row, policy):
    if track.state != "candidate" or track.candidate_loaded:
        return False
    if row.normal_impulse_ns <= 0.0:
        return False
    return _can_strike(row, policy)
def _release_boundaries(tracks, mapped, batch, policy):
    result = []
    for key, track in tracks.items():
        release = _boundary_release(key, track, mapped, batch, policy)
        if release is not None:
            result.append(release)
    return result
def _boundary_release(key, track, mapped, batch, policy):
    if track.state not in ("candidate", "sustained"):
        return None
    if key in mapped:
        return _mapped_release(track, mapped[key], batch, policy)
    return _release_time(replace(track), batch, policy)
def _mapped_release(track, row, batch, policy):
    absent = max(trailing_s(row, batch), _internal_absence(row, batch))
    if absent <= 1.0e-12:
        return None
    end = row.start_s + row.occupied_duration_s
    copy = replace(track, last_occupied_s=end, absent_s=0.0)
    return _release_time(copy, batch, policy, absent)
def _absent_tracks(tracks, mapped, batch, policy, rows, sustained):
    for key in sorted(set(tracks) - set(mapped)):
        _absent_track(tracks[key], batch, policy, rows, sustained)
def _absent_track(track, batch, policy, rows, sustained):
    if track.state not in ("candidate", "sustained"):
        return
    release = _release_time(track, batch, policy)
    end = release or batch.time_s
    rows.extend(_zero_rows(track, batch.time_s - batch.duration_s, end))
    if release is not None:
        _release_track(track, release, sustained)
def _release_track(track, release, sustained):
    track.release_s = release
    if track.state == "sustained":
        _remember_span(track, None, sustained, release)
        track.state = "released"
    else:
        track.state = "separated"
def _present(track, row, batch, policy):
    if track.state in ("separated", "released"):
        track.segment += 1
        track.start_s = row.first_contact_s
        track.candidate_loaded = (
            row.normal_impulse_ns >= _impulse_threshold(policy)
            and row.closing_speed_m_s <= 0.0)
        track.state = "sustained" if _can_strike(row, policy) else "candidate"
        return _strike(row, batch) if track.state == "sustained" else None
    return _candidate_event(track, row, batch, policy)
def _candidate_event(track, row, batch, policy):
    if (track.state != "candidate" or track.candidate_loaded
            or row.normal_impulse_ns <= 0.0):
        return None
    if not _can_strike(row, policy):
        return None
    track.candidate_loaded = True
    track.state = "sustained"
    track.start_s = row.first_contact_s
    return _strike(row, batch)
def _can_strike(row, policy):
    if row.normal_impulse_ns <= 0.0:
        return False
    speed = float(getattr(policy, "impact_closing_speed_m_s", 0.05))
    if row.closing_speed_m_s >= speed:
        return True
    return (row.normal_impulse_ns >= _impulse_threshold(policy)
            and row.closing_speed_m_s > 0.0
            and not row.static_a and not row.static_b)
def _impulse_threshold(policy):
    return float(getattr(policy, "impact_normal_impulse_ns", 0.01))
def _strike(row, batch):
    duration = max(row.occupied_duration_s, 1.0e-12)
    impulse = row.normal_impulse_ns
    contact = ContactRecord(
        row.first_contact_s, row.port_a, row.port_b, row.normal,
        impulse_ns=row.normal_impulse_ns, duration_s=duration,
        peak_force_n=impulse / duration, source="automatic")
    energy = impulse * impulse / (2.0 * _reduced_mass(row))
    return DiscreteStrikeEvent(
        row.first_contact_s, energy, v_impact_m_s=row.closing_speed_m_s,
        tau_c_s=duration, position_m=row.position_world_m, contact=contact)
def _reduced_mass(row):
    if row.static_a:
        return row.mass_b
    if row.static_b:
        return row.mass_a
    return row.mass_a * row.mass_b / (row.mass_a + row.mass_b)
def _friction_rows(track, row, batch, policy, active):
    if track.last_row is not None:
        row = replace(row, normal_world=track.last_row.normal_world,
                      position_world_m=track.last_row.position_world_m)
    track.last_row = row
    track.last_occupied_s = row.start_s + row.occupied_duration_s
    track.absent_s = 0.0
    rows = [_row(row, row.first_contact_s, track.last_occupied_s, True,
                 track.segment)]
    rows = _prefix_rows(rows, track, row, active)
    rows.extend(_trailing_rows(track, row, batch, policy))
    epsilon = float(getattr(policy, "friction_slip_epsilon_m_s", 0.0))
    return tuple(_slip_row(item, epsilon) for item in rows)
def _prefix_rows(rows, track, row, active):
    if not _needs_prefix(track, row, active):
        return rows
    rows.insert(0, _row(row, row.start_s, row.first_contact_s, False,
                        track.segment))
    return rows
def _needs_prefix(track, row, active):
    return (active and row.first_offset > 0 and track.start_s is not None
            and row.first_contact_s > row.start_s)
def _trailing_rows(track, row, batch, policy):
    absent = max(trailing_s(row, batch), _internal_absence(row, batch))
    if absent <= 1.0e-12:
        return ()
    end, released = _trailing_release(track, batch, policy, absent)
    return _tail_row(track, row, end, released)
def _tail_row(track, row, end, released):
    if released:
        track.state = "released"
    if end <= track.last_occupied_s + 1.0e-12:
        return ()
    return (_row(row, track.last_occupied_s, end, False, track.segment),)
def _internal_absence(row, batch):
    boundary = row.first_offset + row.substep_count - row.last_offset - 1
    return max(0, row.longest_absent_substeps - boundary) * (
        batch.duration_s / row.substep_count)
def _slip_row(row, epsilon):
    if not row.occupied or row.slip_speed_m_s > epsilon:
        return row
    return replace(row, power_w=0.0, slip_speed_m_s=0.0,
                   tangential_force_world_n=(0.0, 0.0, 0.0))
def _trailing_release(track, batch, policy, absent):
    release = _release_time(track, batch, policy, absent)
    if release is None:
        track.absent_s = absent
        return batch.time_s, False
    track.release_s = release
    track.state = "released"
    return release, True
def _release_time(track, batch, policy, absent=None):
    if track.last_occupied_s is None:
        return None
    track.absent_s += (absent, batch.duration_s)[absent is None]
    separation = float(getattr(policy, "macro_separation_s", 0.02))
    if track.absent_s + 1.0e-12 < separation:
        return None
    return min(batch.time_s, track.last_occupied_s + separation)
def _zero_rows(track, start, end):
    if end is None or end <= start + 1.0e-12 or track.last_row is None:
        return ()
    return (_row(track.last_row, start, end, False, track.segment),)
def _row(row, start, end, occupied, segment):
    duration = end - start
    load, slip, power, tangent = _measurements(
        row, row.end_s - row.start_s, occupied)
    return AutomaticContactFrictionSource(
        row.source_id, f"{row.source_id}:segment:{segment}", row.world,
        row.shape_pairs[0][0], row.shape_pairs[0][1],
        row.port_a, row.port_b, start, end,
        row.end_s if occupied else end, power, tangent,
        slip, row.slip_distance_m if occupied else 0.0,
        row.position_world_m, row.normal_world, load,
        row.material_a, row.material_b, occupied,
        row.member_a_poses_xyzw, row.member_b_poses_xyzw)
def _measurements(row, duration, occupied):
    if not occupied:
        return 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)
    raw, normal = row.tangential_impulse_ns, row.normal_world
    axial = sum(value * axis for value, axis in zip(raw, normal))
    tangent = tuple((value - axial * axis) / duration
                    for value, axis in zip(raw, normal))
    return (row.normal_impulse_ns / duration, row.slip_distance_m / duration,
            row.friction_work_j / duration, tangent)
def trailing_s(row, batch):
    dt = batch.duration_s / row.substep_count
    return (row.substep_count - row.last_offset - 1) * dt
def _remember_span(track, row, sustained, end=None):
    if row is not None and track.start_s is None:
        track.start_s = row.first_contact_s
    if track.start_s is None:
        return
    sustained.append(AutomaticContactSustainedPair(
        track.source_id, track.last_row.port_a, track.last_row.port_b,
        track.start_s, (end, track.last_occupied_s)[end is None]))
