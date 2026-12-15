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

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def telemetry_audit(root, apply, ports=()):
    """Read ordered telemetry twice without retaining its record history."""
    events = audit_events(
        iter_records(root), apply["n_samples"] / apply["sample_rate"],
        set(ports))
    cache = cache_checks(iter_records(root))
    return events, cache


def observation_ports(scene):
    """Return the fixed scene's fully qualified acoustic port identities."""
    return {f"{obj.id}.{element.id}.{port.id}"
            for obj in scene.group_objects
            for element in obj.spec.elements for port in element.ports}


def render_and_validate(root, manifest, mapping, wav_out, artifacts, repeat):
    from sensetwin.sensors.audio.pbr_engine.render.session import (
        run_streaming_render,
    )
    renderer = streaming_renderer(root)
    rendered = run_streaming_render(manifest, str(wav_out), renderer=renderer)
    _validate_render_bindings(rendered, mapping)
    wav = measure_wav(wav_out, mapping["n_samples"] / mapping["sample_rate"])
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
    from sensetwin.sensors.audio.pbr_engine.render.session import (
        run_streaming_render,
    )
    wav_out = Path(wav_out)
    path = wav_out.with_name(wav_out.name + ".repeat")
    repeat_root = Path(root) / "repeat-render"
    repeat_manifest = replace(
        manifest, telemetry_root=str(repeat_root))
    try:
        run_streaming_render(
            repeat_manifest, str(path), renderer=streaming_renderer(root))
        duration = mapping["n_samples"] / mapping["sample_rate"]
        return measure_wav(path, duration)["sha256"]
    finally:
        path.unlink(missing_ok=True)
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


def bounded_evidence(current, short_report, metrics, cache_bytes):
    reference = read_json(short_report) if short_report else {"resources": {}}
    long_metrics = reference.get("result", {}).get("metrics", {})
    reference["resources"].setdefault(
        "warmup_complete", long_metrics.get("warmup_complete", False))
    current = {**current, "warmup_complete": metrics.get("warmup_complete")}
    return bounded_result(
        reference["resources"], current,
        [long_metrics.get("working_set_bytes"),
         metrics.get("working_set_bytes")],
        cache_bytes, metrics.get("cache_total_limit_bytes", 64 * 1024 * 1024))


def pcm_reference(long_report):
    """Return strict channel hashes from a prior complete benchmark report."""
    if not long_report:
        return None
    reference = read_json(long_report)
    hashes = reference.get("result", {}).get("wav", {}).get("sha256")
    return hashes if valid_pcm_hashes(hashes) else None
