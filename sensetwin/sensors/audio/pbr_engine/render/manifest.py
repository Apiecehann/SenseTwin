"""Fixed bounded render manifests and working-set metrics."""
from __future__ import annotations

from dataclasses import dataclass, fields

_APPLIED_SCALARS = (
    "captured_work_j", "allowance_work_j", "active_friction_samples",
    "push_onset_count", "motion_unknown_count")


@dataclass
class RenderManifest(dict):
    """Fixed streaming render result; supports mapping and attribute access."""

    path: str
    input_hash: str
    apply_hash: str
    sample_count: int
    channels: int
    metrics: dict
    device: str = "cpu"
    fallback_count: int = 0
    batch_count: int = 0
    cache_count: int = 0
    window_count: int = 0
    active_friction_window_count: int = 0
    active_friction_contiguous_runs: int = 0
    device_count: int = 0
    code_hash: str = ""
    event_count: int = 0
    friction_chunk_count: int = 0

    def __post_init__(self) -> None:
        for item in fields(self):
            self[item.name] = getattr(self, item.name)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def build_manifest(session, input_hash, apply_hash,
                   policy_hash, code_hash, event_count,
                   friction_chunk_count) -> RenderManifest:
    renderer = session.renderer
    metadata = {**getattr(session, "metadata", {}),
                 **dict(getattr(renderer, "_stream_metadata", {}))}
    cache_stats = getattr(renderer, "_stream_cache_stats", {})
    device = metadata.get("device", "cpu")
    result = RenderManifest(
        path=str(session.pcm_path), input_hash=input_hash,
        apply_hash=apply_hash, sample_count=session.metrics.sample_count,
        channels=session.channels, metrics=session.metrics.as_dict(),
        window_count=session.window_count,
        batch_count=getattr(renderer, "_stream_batch_count", 0),
        fallback_count=getattr(renderer, "_stream_fallback_count", 0),
        cache_count=len(getattr(renderer, "_derived_cache", ())),
        active_friction_window_count=session.metrics.active_count,
        active_friction_contiguous_runs=session.metrics.active_runs,
        device_count=int(device != "cpu"), device=device,
        code_hash=code_hash, event_count=event_count,
        friction_chunk_count=friction_chunk_count)
    result.metrics.update({
        "working_set_bytes": _working_set_bytes(),
        "warmup_complete": session.window_count >= 2,
        "window_count": session.window_count,
        "active_friction_window_count": session.metrics.active_count,
        "active_friction_contiguous_runs": session.metrics.active_runs,
        "device_count": result.device_count,
        "fallback_count": result.fallback_count,
        **_cache_metrics(cache_stats),
        **_derived_cache_metrics(renderer, cache_stats),
    })
    result.update(metadata)
    result["policy_hash"] = policy_hash
    return result


def add_applied_metrics(result, apply_metrics, window_metrics,
                        contact_event_count,
                        push_onset_count) -> RenderManifest:
    """Attach fixed applied-contact scalars without retaining source arrays."""
    source = {**window_metrics, **apply_metrics}
    pushes = int(source.get("push_onset_count", push_onset_count))
    contacts = _contact_count(source, contacts=contact_event_count,
                              pushes=pushes)
    applied = {"push_onset_count": pushes, "contact_event_count": contacts}
    for name in _APPLIED_SCALARS:
        if name in source:
            applied[name] = float(source[name])
    applied["push_onset_count"] = pushes
    result.update(applied)
    result.metrics.update(applied)
    return result


def _contact_count(source, *, contacts, pushes) -> int:
    total = source.get("event_count")
    return contacts if total is None else max(0, int(total) - pushes)


def update_metadata(session, meta) -> None:
    rows = meta.get("modal_energy", {})
    if not rows:
        return
    summary = session.metadata.setdefault(
        "modal_energy_summary", dict.fromkeys((
            "input_work_j", "radiated_energy_j", "nonradiative_loss_j",
            "vibration_energy_j"), 0.0))
    for name in summary:
        summary[name] += sum(float(row.get(name, 0.0))
                             for row in rows.values())


def _cache_metrics(stats) -> dict:
    pairs = int(stats.get("pair_plans", 0))
    facets = int(stats.get("facet_plans", 0))
    return {
        "cache_entries": pairs + facets, "cache_bytes": int(
            stats.get("bytes_used", 0)),
        "pair_plans": pairs, "facet_plans": facets,
        "cache_limit_bytes": int(stats.get("byte_limit", 64 * 1024 * 1024)),
        "pair_plan_limit": int(stats.get("pair_limit", 64)),
        "facet_plan_limit": int(stats.get("facet_limit", 16)),
    }


def _derived_cache_metrics(renderer, stats) -> dict:
    cache = getattr(renderer, "_derived_cache", ())
    byte_stats = getattr(cache, "byte_stats", {})
    entries = int(stats.get("pair_plans", 0)) + int(
        stats.get("facet_plans", 0))
    pair_limit = int(stats.get("byte_limit", 64 * 1024 * 1024))
    derived_limit = int(byte_stats.get("byte_limit", 0))
    entry_limit = int(stats.get("pair_limit", 64)) + int(
        stats.get("facet_limit", 16)) + int(
            byte_stats.get("entry_limit", 0))
    return {"cache_entries": entries + len(cache),
            "cache_bytes": int(stats.get("bytes_used", 0)) + int(
                byte_stats.get("bytes", 0)),
            "cache_limit_bytes": pair_limit + derived_limit,
            "cache_total_limit_bytes": pair_limit + derived_limit,
            "cache_entry_limit": entry_limit,
            "cache_budget_count": 2 if derived_limit else 1}


def _working_set_bytes() -> int:
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.Process().memory_info().rss)
