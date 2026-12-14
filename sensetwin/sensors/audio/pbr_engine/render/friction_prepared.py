"""Compile bilateral friction sources into reusable modal drive plans."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.friction_tracks import resample_friction_source_active
from ..physics.graph.traction import (
    assembly_traction_frame, assembly_traction_map, channel_frame,
    rotate_traction_map,
)
from ..physics.graph.spec import split_port_ref
from ..physics.group.traction_routing import route_traction_pair
from ..physics.listener import AssemblyRadiationSource
from ..physics.posed_radiation import PosedRadiationSource
from ..physics.radiation_cache import ComponentRadiationCache
from .friction_geometry import (
    component_pose_tracks, contact_position, frozen_traction_force,
)
from .friction_source_plan import (
    FrictionRenderError, has_pair_poses, source_plan,
)
from .friction_windows import prepare_bank_window
from .prepared import readonly, readonly_bank

@dataclass(frozen=True)
class FrictionBankPlan:
    """One group bank and the source's signed generalized force track."""
    group: str
    bank: object
    drive: np.ndarray
    start: int = 0
    members: tuple[str, ...] = ()
    identity: object = None


@dataclass(frozen=True)
class FrictionSourcePlan:
    """One independent source's coherent banks, direct position and power."""
    source: object
    banks: tuple[FrictionBankPlan, ...]
    position: np.ndarray
    power_w: np.ndarray
    start: int
    owner: str
    scale: float = 1.0


@dataclass(frozen=True)
class PreparedFrictionRender:
    """All source state shared by reference and listener renders."""
    sources: tuple[FrictionSourcePlan, ...]
    n_samples: int
    meta: dict
    impacts: tuple = ()
    cache: ComponentRadiationCache = field(
        default_factory=ComponentRadiationCache)

    def render_raw(self, renderer, direct: bool) -> tuple[np.ndarray, dict]:
        """Render friction and discrete events before one finalization."""
        from .friction import render_prepared_raw
        from .friction_impacts import render_friction_impacts
        audio, meta = render_prepared_raw(renderer, self, direct)
        render_friction_impacts(
            renderer, self.impacts, self.n_samples, audio)
        meta["radiation_cache"] = self.cache.stats
        return audio, meta

    @property
    def object_energy(self) -> bool:
        return True

    def render(self, renderer, obs) -> tuple[np.ndarray, dict]:
        """Render and finalize one reference or listener channel."""
        audio, meta = self.render_raw(renderer, self.meta["friction_direct"])
        pcm, budget = renderer._finalize_object_pressure(audio)
        return pcm, {**meta, **budget}


def prepare_friction_source(renderer, obs, *, direct: bool | None = None,
                            plans=None) -> PreparedFrictionRender:
    """Resample, route and freeze every source once per observation."""
    _require_native(renderer)
    enabled = _direct_mode(obs, direct)
    _require_structural(enabled)
    active, silent = _sample_sources(obs)
    available = _available_plans(obs, plans) if active else ()
    cache = ComponentRadiationCache()
    prepared = tuple(_prepare_source(obs, source, available, cache, start)
                     for source, start in active)
    sources, impacts, energy = _prepare_energy(renderer, obs, prepared)
    _freeze(sources)
    meta = {**_meta(sources, enabled, silent), **energy}
    return PreparedFrictionRender(sources, obs.n_samples, meta, impacts, cache)


def _available_plans(obs, plans) -> tuple:
    if plans is not None:
        return tuple(plans)
    return _plans(obs) if obs.friction_sources else ()


def _require_native(renderer) -> None:
    batch = getattr(renderer, "native_batch", None)
    if not callable(getattr(batch, "run", None)):
        raise FrictionRenderError(
            "Friction rendering requires the native PBR batch ABI")


def _require_structural(enabled: bool) -> None:
    if enabled:
        from .modal_energy import ModalEnergyError
        raise ModalEnergyError(
            "Direct friction requires a calibrated Pa/N radiation coefficient "
            "and owner/work allocation")


def _prepare_energy(renderer, obs, prepared):
    from .friction_impacts import prepare_friction_impacts
    from .modal_energy import merge_energy_metadata
    from .modal_energy_impacts import audit_impacts
    from .modal_energy_objects import OwnerMap, prepare_energy_sources
    impacts = prepare_friction_impacts(renderer, obs)
    owners = _owner_map(prepared, impacts)
    sources, energy = prepare_energy_sources(
        renderer, prepared, obs.n_samples, owners)
    impact_metadata = audit_impacts(renderer, impacts, obs.n_samples, owners)
    friction_work = _input_work(energy)
    impact_work = _input_work(impact_metadata)
    energy = merge_energy_metadata(energy, impact_metadata)
    energy.update({"friction_input_work_j": friction_work,
                   "impact_input_work_j": impact_work})
    return sources, impacts, energy


def _input_work(energy):
    return float(sum(row["input_work_j"]
                     for row in energy.get("modal_energy", {}).values()))


def _owner_map(prepared, impacts):
    from .modal_energy_objects import OwnerMap
    owners = OwnerMap(prepared)
    for impact in impacts:
        for compiled_group in impact.plan.groups:
            group = compiled_group.group
            owners.register(tuple(member.id for member in group.members))
    return owners


def _freeze(prepared) -> None:
    for item in prepared:
        readonly(item.position, item.power_w)
        for bank in item.banks:
            readonly(bank.drive)
            readonly_bank(bank.bank)


def _direct_mode(obs, direct) -> bool:
    value = (getattr(obs, "friction_direct", False)
             if direct is None else direct)
    if type(value) is not bool:
        raise FrictionRenderError("friction_direct must be boolean")
    return value


def _plans(obs) -> tuple:
    if not obs.group_objects:
        raise FrictionRenderError(
            "friction_sources require group_objects for group_impact"
        )
    if has_pair_poses(obs):
        return ()
    from .group_timeline import compile_authored_timeline
    timeline = compile_authored_timeline(obs)
    return tuple((item.start_s, item.end_s, item.plan)
                 for item in timeline.intervals)


def _sample_sources(obs):
    sampled = tuple(resample_friction_source_active(source, obs.n_samples)
                    for source in obs.friction_sources)
    active = tuple(item for item in sampled if item[0] is not None)
    return active, len(sampled) - len(active)


def _prepare_source(obs, source, plans, cache, start):
    plan = source_plan(obs, source, plans)
    routes = _routes(plan, source)
    banks = tuple(_bank_plan(plan, source, route, members, cache, start)
                  for route, members in routes)
    return FrictionSourcePlan(
        source, banks, contact_position(source),
        np.asarray(source.power_w, dtype=np.float64), start,
        f"{source.member_a}|{source.member_b}", scale=1.0)


def _routes(plan, source) -> tuple:
    group_of = {member.id: item.group.id
                for item in plan.groups for member in item.group.members}
    compiled = {item.group.id: item.compiled for item in plan.groups}
    try:
        modal_a = _group_map(
            compiled[group_of[source.member_a]], source.port_a)
        modal_b = _group_map(
            compiled[group_of[source.member_b]], source.port_b)
    except (KeyError, StopIteration) as error:
        raise FrictionRenderError(
            f"Friction segment {source.segment_id!r} names no compiled group"
        ) from error
    routed = route_traction_pair(group_of[source.member_a], modal_a,
                                 group_of[source.member_b], modal_b)
    if len(routed) == 1:
        return ((routed[0], ("member_a", "member_b")),)
    return ((routed[0], ("member_a",)),
            (routed[1], ("member_b",)))


def _group_map(compiled, reference: str) -> np.ndarray:
    element_id, port_id = split_port_ref(reference)
    port = _port(compiled, element_id, port_id)
    frame = _group_frame(compiled, reference, port)
    return rotate_traction_map(assembly_traction_map(compiled, reference),
                               frame)


def _port(compiled, element_id: str, port_id: str):
    element = next(item for item in compiled.spec.elements
                   if item.id == element_id)
    return next(item for item in element.ports if item.id == port_id)


def _group_frame(compiled, reference: str, port) -> np.ndarray:
    local = assembly_traction_frame(compiled, reference)
    normal, direction = _group_axes(port)
    if normal is None:
        return local
    return channel_frame(normal, direction)


def _group_axes(port):
    if not _has_group_frame(port):
        return None, None
    return (port.group_normal or port.normal,
            port.group_direction or port.direction)


def _has_group_frame(port) -> bool:
    return port.group_normal is not None or port.group_direction is not None


def _bank_plan(plan, source, route, members, cache, start) -> FrictionBankPlan:
    item = next(item for item in plan.groups if item.group.id == route.group)
    bank = _posed_bank(item.compiled, source, len(source.power_w), cache)
    forces = tuple(frozen_traction_force(source, member) for member in members)
    drive = np.sum([sign * rows @ force.T
                    for sign, rows, force in zip(
                        route.signs, route.rows, forces)], axis=0)
    drive = drive / bank.mass_kg[:, None]
    drive = _prepared_drive(bank, drive, start, start + len(source.power_w))
    members = tuple(sorted(member.id for member in item.group.members))
    return FrictionBankPlan(route.group, bank, np.ascontiguousarray(drive),
                            start=start, members=members,
                            identity=item.compiled.bank)


def _prepared_drive(bank, drive, start: int, n_samples: int):
    window = prepare_bank_window(bank, drive, start, n_samples)
    if window is None:
        return drive
    local = window.drive(drive)
    return np.pad(local, ((0, 0), (window.start - start, 0)))


def _posed_bank(compiled, source, n_samples: int, cache):
    base = compiled.radiation_source
    if not isinstance(base, AssemblyRadiationSource):
        raise FrictionRenderError(
            "Friction rendering requires assembled pose-aware radiation"
        )
    poses = component_pose_tracks(source, compiled, n_samples)
    return replace(compiled.bank, radiation_source=PosedRadiationSource(
        base, poses, cache))


def _meta(prepared, direct: bool, silent: int) -> dict:
    groups = {bank.group for item in prepared for bank in item.banks}
    modes = sum(len(bank.bank.frequency_hz)
                for item in prepared for bank in item.banks)
    return {"active": bool(prepared), "mechanism": "group_impact",
            "friction_sources": len(prepared), "groups": len(groups),
            "modes": int(modes), "friction_direct": direct,
            "silent_friction_sources": silent}
