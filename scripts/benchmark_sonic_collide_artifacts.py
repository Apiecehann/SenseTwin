"""Bounded streaming artifact hashes and ordered JSONL telemetry reads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

BLOCK_BYTES = 1024 * 1024


def sha256_file(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _chunk_path(root, chunk):
    return Path(root) / chunk.get("path", chunk.get("name", ""))


def iter_chunks(root, manifest):
    """Verify streamed chunk hashes before yielding ordered records."""
    yield from _iter_chunk_records(root, manifest.get("chunks", []))


def _iter_chunk_records(root, chunks):
    chunk_previous = -1
    record_previous = [-1]
    for index, chunk in enumerate(chunks):
        path = _chunk_path(root, chunk)
        _verify_chunk(path, chunk)
        chunk_previous = _verify_sequence(chunk, index, chunk_previous)
        with path.open("r", encoding="utf-8") as stream:
            yield from _iter_records(stream, record_previous)


def _iter_records(stream, previous):
    for line in stream:
        record = json.loads(line)
        _verify_record_sequence(record, previous)
        yield record


def _verify_record_sequence(record, previous):
    if "seq" not in record:
        return
    if record["seq"] <= previous[0]:
        raise ValueError("telemetry record sequence is not increasing")
    previous[0] = record["seq"]


def _verify_chunk(path, chunk):
    metadata = sha256_file(path)
    if metadata["sha256"] != chunk.get("sha256"):
        raise ValueError(f"telemetry chunk hash mismatch: {path}")
    if metadata["bytes"] != chunk.get("bytes", metadata["bytes"]):
        raise ValueError(f"telemetry chunk size mismatch: {path}")


def _verify_sequence(chunk, index, previous):
    sequence = chunk.get("sequence", chunk.get("chunk", index))
    if sequence <= previous:
        raise ValueError("telemetry chunk sequence is not increasing")
    return sequence


def iter_records(root):
    """Open a telemetry root containing a chunk-spool manifest."""
    root = Path(root)
    yield from _iter_chunk_records(root, _manifest_chunks(root))


def _manifest_chunks(root):
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header.get("complete") is not True:
            raise ValueError("telemetry manifest is not complete")
        for line in stream:
            yield json.loads(line)


def artifact_bindings(artifacts, wav_path, apply_manifest, render_manifest):
    """Bind evidence to observation, policy, code and PCM identities."""
    def field(manifest, name):
        if isinstance(manifest, dict):
            return manifest.get(name)
        return getattr(manifest, name, None)

    return {
        "observation": sha256_file(artifacts / "audio_observation.npz"),
        "automatic_contacts": sha256_file(
            artifacts / "automatic_contacts.npz"),
        "policy": field(apply_manifest, "policy_hash"),
        "code": field(apply_manifest, "code_hash"),
        "input": field(apply_manifest, "input_hash"),
        "apply": field(apply_manifest, "apply_hash") or field(
            render_manifest, "apply_hash"),
        "render": field(render_manifest, "apply_hash"),
        "pcm": sha256_file(wav_path),
    }


def bindings_valid(bindings, expected):
    required = ("observation", "automatic_contacts", "policy", "code",
                "input", "apply", "render", "pcm")
    if any(not bindings.get(key) for key in required):
        return False
    if bindings["apply"] != bindings["render"]:
        return False
    return all(_binding_matches(bindings[key], expected.get(key))
               for key in _BOUND_INPUTS)


_BOUND_INPUTS = ("observation", "automatic_contacts", "policy", "code",
                 "input")


def _binding_value(value):
    return value.get("sha256") if isinstance(value, dict) else value


def _binding_matches(actual, wanted):
    return _binding_value(actual) == _binding_value(wanted)
