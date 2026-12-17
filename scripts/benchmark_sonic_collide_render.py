"""Streaming render execution, telemetry audit and artifact provenance."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from shutil import rmtree

from scripts.benchmark_sonic_collide_artifacts import (
    artifact_bindings, bindings_valid, iter_records, read_json, sha256_file,
)
from scripts.benchmark_sonic_collide_checks import (
    audit_events, bounded_result, cache_checks, valid_pcm_hashes,
)
from scripts.benchmark_sonic_collide_metrics import measure_wav
from scripts.benchmark_sonic_collide_repeat_render import (
    isolated_repeat_render,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def provenance_evidence():
    """Bind capture, apply, render and acceptance sources independently."""
    from sensetwin.sensors.audio.automatic_contact_provenance import (
        source_identity,
    )
    return {stage: source_identity(stage)
            for stage in ("capture", "apply", "render", "acceptance")}


def provenance_checks(result):
    actual = result.get("provenance", {})
    expected = result.get("expected_provenance", {})
    stages = ("capture", "apply", "render", "acceptance")
    checks = {f"{stage}_code_bound": _identity_matches(
        actual.get(stage), expected.get(stage)) for stage in stages}
    checks["dirty_working_tree_identity_bound"] = all(
        isinstance(actual.get(stage), dict)
        and actual[stage].get("working_tree_hash")
        == expected.get(stage, {}).get("working_tree_hash")
        for stage in stages)
    native = actual.get("render", {}).get("files", {}).get(
        "build/native/Release/pbr_principled.dll")
    checks["native_library_bound"] = bool(native) and native == (
        expected.get("render", {}).get("files", {}).get(
            "build/native/Release/pbr_principled.dll"))
    return checks


def _identity_matches(actual, expected):
    return (isinstance(actual, dict) and isinstance(expected, dict)
            and bool(actual.get("sha256"))
            and actual.get("sha256") == expected.get("sha256")
            and actual.get("files") == expected.get("files"))


def native_library_path(root):
    """Require the current Release ABI instead of a stale build directory."""
    path = root / "build/native/Release/pbr_principled.dll"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def streaming_renderer(root):
    from sensetwin.sensors.audio import pbr_engine

    return pbr_engine.PBRPhysicalRenderer(
        pbr_engine.PBRAcousticLibrary(), native_library_path(REPO_ROOT))


def telemetry_audit(root, apply, ports=(), policy=None):
    """Read ordered telemetry twice without retaining its record history."""
    events = audit_events(
        iter_records(root), apply["n_samples"] / apply["sample_rate"],
        set(ports), policy)
    cache = cache_checks(iter_records(root))
    return events, cache


def observation_ports(scene):
    """Return the fixed scene's fully qualified acoustic port identities."""
    return {f"{obj.id}.{element.id}.{port.id}"
            for obj in scene.group_objects
            for element in obj.spec.elements for port in element.ports}


def render_and_validate(root, manifest, mapping, wav_out, artifacts,
                        observation, repeat):
    from sensetwin.learning.visualization.render_driver import (
        finalize_observation_render,
    )
    renderer = streaming_renderer(root)
    rendered = finalize_observation_render(
        observation, str(wav_out), renderer=renderer, apply_manifest=manifest)
    _validate_render_bindings(rendered, mapping)
    events, cache = telemetry_audit(
        manifest.telemetry_root, mapping,
        observation_ports(observation.scene),
        policy=mapping.get("impact_policy"))
    wav = measure_wav(wav_out, mapping["n_samples"] / mapping["sample_rate"],
                      events.get("first_radiating_event_s"))
    rendered.metrics.update(events, delivery_peak=wav["peak"])
    bindings = artifact_bindings(artifacts, wav_out, mapping, rendered)
    expected = expected_bindings(artifacts, manifest.contacts_path)
    bindings["valid"] = bindings_valid(bindings, expected)
    repeat_hash = _repeat_render(
        root, manifest, mapping, wav_out) if repeat else None
    return wav, bindings, repeat_hash, rendered


def _validate_render_bindings(rendered, mapping):
    for name in ("input_hash", "policy_hash", "code_hash"):
        if getattr(rendered, name, None) != mapping.get(name):
            raise ValueError(f"render manifest {name} does not match apply")


def _repeat_render(root, manifest, mapping, wav_out):
    """Render again in a fresh process, never sharing CUDA/native state."""
    repeat_root = Path(root) / "repeat-render"
    temporary = repeat_root / "temporary"
    temporary.mkdir(parents=True, exist_ok=True)
    path = repeat_root / "rendered.wav"
    repeat_manifest = replace(
        manifest, telemetry_root=str(repeat_root))
    try:
        return isolated_repeat_render(repeat_manifest, path, temporary)
    finally:
        rmtree(repeat_root, ignore_errors=True)


def expected_bindings(artifacts, contacts_path):
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    reader = open_automatic_contacts(contacts_path)
    return {"observation": reader.manifest.get("source_observation_hash"),
        "automatic_contacts": sha256_file(
            artifacts / "automatic_contacts.npz")["sha256"],
        "policy": reader.manifest.get("policy_hash"),
        "input": sha256_file(contacts_path)["sha256"],
        "code": reader.manifest.get("code_hash")}


def bounded_evidence(current, short_report, metrics, cache_bytes, *,
                     render_metrics=None):
    """Compare apply boundaries only; keep render resources separate."""
    reference = read_json(short_report) if short_report else {"resources": {}}
    long_apply = _long_apply_resources(reference)
    current_apply = _current_apply_resources(
        current, metrics, render_metrics is not None)
    result = bounded_result(
        current_apply, long_apply,
        [long_apply.get("working_set_bytes"),
         current_apply.get("working_set_bytes")],
        cache_bytes, metrics.get("cache_total_limit_bytes", 64 * 1024 * 1024))
    result["comparison_stage"] = "apply"
    result["long_apply_source"] = long_apply["source"]
    result["short_apply_peak_rss_bytes"] = current_apply.get("peak_rss_bytes")
    result["long_apply_working_set_bytes"] = long_apply.get(
        "working_set_bytes")
    result["short_apply_working_set_bytes"] = current_apply.get(
        "working_set_bytes")
    if render_metrics is not None:
        result["render"] = _render_resources(current, render_metrics)
    return result


def _long_apply_resources(report):
    resources = report.get("resources", {})
    metrics = report.get("result", {}).get("metrics", {})
    warmup = metrics.get("warmup_complete", resources.get(
        "warmup_complete", False))
    peak = metrics.get("apply_peak_rss_bytes")
    working = metrics.get("apply_working_set_bytes")
    if peak is not None and working is not None:
        source = "apply_boundary_metrics"
    elif report.get("render") is not True and not report.get("wav_out"):
        peak = resources.get("peak_rss_bytes")
        working = metrics.get("working_set_bytes")
        source = "legacy_apply_only_report"
    else:
        peak, working, source = None, None, "unavailable_full_render_report"
    return {"peak_rss_bytes": peak, "working_set_bytes": working,
            "warmup_complete": warmup, "source": source}


def _current_apply_resources(current, metrics, require_explicit):
    if require_explicit:
        peak = metrics.get("apply_peak_rss_bytes")
        working = metrics.get("apply_working_set_bytes")
    else:
        peak = metrics.get("apply_peak_rss_bytes",
                           current.get("peak_rss_bytes"))
        working = metrics.get("apply_working_set_bytes",
                              metrics.get("working_set_bytes"))
    return {"peak_rss_bytes": peak, "working_set_bytes": working,
            "warmup_complete": metrics.get("warmup_complete")}


def _render_resources(current, metrics):
    return {
        "peak_rss_bytes": metrics.get("render_peak_rss_bytes",
                                      current.get("peak_rss_bytes")),
        "working_set_bytes": metrics.get("render_working_set_bytes",
                                         metrics.get("working_set_bytes")),
    }


def pcm_reference(long_report):
    """Return strict channel hashes from a prior complete benchmark report."""
    if not long_report:
        return None
    reference = read_json(long_report)
    hashes = reference.get("result", {}).get("wav", {}).get("sha256")
    return hashes if valid_pcm_hashes(hashes) else None
