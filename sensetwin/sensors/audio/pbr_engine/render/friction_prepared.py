"""Compile bilateral sources, then serially audit and freeze render plans."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from time import perf_counter

from ..core.friction_tracks import resample_friction_source_active
from ..physics.graph.component_cache import ComponentBuildCache
from ..physics.posed_radiation import PosedRadiationSource
from ..physics.radiation_cache import ComponentRadiationCache
from ..preparation.pool import compile_sources
from .friction_bank import (
    FrictionBankPlan, FrictionSourcePlan, _group_map, prepare_bank_source,
)
from .friction_source_plan import FrictionRenderError, has_pair_poses
from .listener import active_listener
from .prepared import readonly, readonly_bank


@dataclass(frozen=True)
class PreparedFrictionRender:
    """All source state shared by reference and listener renders."""
    sources: tuple[FrictionSourcePlan, ...]
    n_samples: int
    meta: dict
    impacts: tuple = ()
    cache: ComponentRadiationCache = field(
        default_factory=ComponentRadiationCache)

    def render_raw(self, renderer, direct: bool) -> tuple:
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

    def render(self, renderer, obs) -> tuple:
        """Render and finalize one reference or listener channel."""
        audio, meta = self.render_raw(renderer, self.meta["friction_direct"])
        apply_gain = active_listener.get() is None
        pcm, budget = renderer._finalize_object_pressure(
            audio, apply_gain=apply_gain)
        return pcm, {**meta, **budget}

    def clone_for_channel(self) -> PreparedFrictionRender:
        """Share compiled state while isolating mutable radiation caches."""
        cache = ComponentRadiationCache()
        sources = tuple(_clone_source(item, cache) for item in self.sources)
        return PreparedFrictionRender(
            sources, self.n_samples, dict(self.meta), self.impacts, cache)

    def render_channels(self, renderer, obs, contexts) -> list:
        """Render ordered microphones with one shared friction state pass."""
        from .friction_channels import render_prepared_channels
        from .friction_impacts import render_friction_impacts

        audio = render_prepared_channels(renderer, self, contexts)
        results = []
        for context, channel in zip(contexts, audio):
            token = active_listener.set(context)
            try:
                render_friction_impacts(
                    renderer, self.impacts, self.n_samples, channel)
                pcm, budget = renderer._finalize_object_pressure(
                    channel, apply_gain=False)
                meta = {**self.meta, "radiation_cache": self.cache.stats,
                        **budget}
                results.append((pcm, meta))
            finally:
                active_listener.reset(token)
        return results


def _clone_source(source, cache) -> FrictionSourcePlan:
    banks = tuple(_clone_bank(bank, cache) for bank in source.banks)
    return replace(source, banks=banks)


def _clone_bank(bank, cache) -> FrictionBankPlan:
    radiation = bank.bank.radiation_source
    if not isinstance(radiation, PosedRadiationSource):
        raise FrictionRenderError(
            "Friction channel clones require posed radiation sources")
    isolated = copy(radiation)
    object.__setattr__(isolated, "cache", cache)
    isolated.__dict__.pop("_constant_gains", None)
    return replace(bank, bank=replace(bank.bank, radiation_source=isolated))


def prepare_friction_source(
        renderer, obs, *, direct: bool | None = None, plans=None,
        workers=None) -> PreparedFrictionRender:
    """Resample, route and freeze every source once per observation."""
    started = perf_counter()
    _require_native(renderer)
    enabled = _direct_mode(obs, direct)
    _require_structural(enabled)
    active, silent = _sample_sources(obs)
    available = _available_plans(obs, plans) if active else ()
    cache = ComponentRadiationCache()
    build_cache = _build_cache(renderer, obs)
    before = build_cache.stats
    prepared, compile_meta = compile_sources(
        active, lambda item: prepare_bank_source(
            obs, item[0], available, cache, build_cache, item[1]),
        workers=workers)
    sources, impacts, energy = _prepare_energy(renderer, obs, prepared)
    _freeze(sources)
    after = build_cache.stats
    meta = {**_meta(sources, enabled, silent), **energy,
            "compile": _compile_meta(
                started, compile_meta, _cache_delta(before, after),
                silent, len(prepared))}
    return PreparedFrictionRender(sources, obs.n_samples, meta, impacts, cache)


def _build_cache(renderer, obs):
    if hasattr(obs, "_stream_core_count"):
        cache = getattr(renderer, "_component_build_cache", None)
        if cache is None:
            cache = ComponentBuildCache(cache_assemblies=True)
            renderer._component_build_cache = cache
        return cache
    return ComponentBuildCache()


def _cache_delta(before, after):
    return {name: after[name] - before[name]
            for name in ("hits", "misses")}


def _compile_meta(started, compile_meta, build_cache, silent, active) -> dict:
    return {**compile_meta, "prepare_s": perf_counter() - started,
            "component_cache_hits": build_cache["hits"],
            "component_cache_misses": build_cache["misses"],
            "active_sources": active, "silent_sources": silent}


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
    if getattr(obs, "contact_points", None) is not None:
        from .point_energy import prepare_point_energy
        return prepare_point_energy(renderer, obs, prepared)
    from .friction_impacts import prepare_friction_impacts
    from .modal_energy import (
        energy_contribution_totals, merge_energy_metadata, modal_energy_totals,
    )
    from .modal_energy_impacts import audit_impacts
    from .modal_energy_objects import OwnerMap, prepare_energy_sources
    impacts = prepare_friction_impacts(renderer, obs)
    owners = _owner_map(prepared, impacts)
    sources, energy = prepare_energy_sources(
        renderer, prepared, obs.n_samples, owners)
    impact_metadata = audit_impacts(renderer, impacts, obs.n_samples, owners)
    friction = modal_energy_totals(energy)
    impact = modal_energy_totals(impact_metadata)
    energy = merge_energy_metadata(energy, impact_metadata)
    energy.update({name: impact_metadata[name]
                   for name in ("impact_direct", "impact_diagnostics",
                                "impact_clusters")
                   if name in impact_metadata})
    energy.update(energy_contribution_totals("friction", friction))
    energy.update(energy_contribution_totals("impact", impact))
    return sources, impacts, energy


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
            "friction_sources require group_objects for group_impact")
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


def _meta(prepared, direct: bool, silent: int) -> dict:
    groups = {bank.group for item in prepared for bank in item.banks}
    modes = sum(len(bank.bank.frequency_hz)
                for item in prepared for bank in item.banks)
    return {"active": bool(prepared), "mechanism": "group_impact",
            "friction_sources": len(prepared), "groups": len(groups),
            "modes": int(modes), "friction_direct": direct,
            "silent_friction_sources": silent}
