"""Resolve the evidence document an observation refers to."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evidence_io import (
    _cached,
    _close_adapter,
    _hash_differs,
    _json_bytes,
    _json_document,
    _read_bytes,
)
from .evidence_paths import _evidence_dir
from .evidence_sha import (
    _arrival_index,
    _document_records,
    _elastic_index,
    _first_match,
    _fluid_index,
    _sha_key,
    _source_index,
    _text,
)


_ADAPTER_CACHE: OrderedDict = OrderedDict()

_FLUID_SHA_CACHE: OrderedDict = OrderedDict()

_SOURCE_SHA_CACHE: OrderedDict = OrderedDict()

_ELASTIC_SHA_CACHE: OrderedDict = OrderedDict()

_ARRIVAL_SHA_CACHE: OrderedDict = OrderedDict()


def clear_caches() -> None:
    """Clear all process-local evidence indices and adapters; idempotent."""
    for cache in (_FLUID_SHA_CACHE, _SOURCE_SHA_CACHE, _ELASTIC_SHA_CACHE,
                  _ARRIVAL_SHA_CACHE):
        cache.clear()
    for adapter in tuple(_ADAPTER_CACHE.values()):
        _close_adapter(adapter)
    _ADAPTER_CACHE.clear()


# --- measured source documents ----------------------------------------------


def _lookup_source_json_by_sha(canonical_root: Path, source_sha256: str,
                               ) -> dict[str, Any] | None:
    """Resolve a document purely by content SHA256, never by task identity."""
    if not source_sha256:
        return None
    key = str(canonical_root)
    path = _source_path(key, canonical_root, source_sha256)
    document = _verified_source(path, source_sha256)
    if document is not None:
        return document
    if path is None or not path.is_file():
        return None
    rescanned = _rescanned_source_path(key, canonical_root, source_sha256)
    return _verified_source(rescanned, source_sha256)


def _source_path(key: str, canonical_root: Path, source_sha256: str,
                 ) -> Path | None:
    """The indexed file carrying a content hash, scanning when it is unknown."""
    index = _SOURCE_SHA_CACHE.get(key)
    if index is not None and source_sha256 not in index:
        _SOURCE_SHA_CACHE.pop(key, None)
    index = _cached(_SOURCE_SHA_CACHE, key,
                    lambda: _source_index(canonical_root))
    return index.get(source_sha256)


def _rescanned_source_path(key: str, canonical_root: Path, source_sha256: str,
                           ) -> Path | None:
    """The indexed file for a content hash, after dropping a stale index."""
    _SOURCE_SHA_CACHE.pop(key, None)
    return _source_path(key, canonical_root, source_sha256)


def _verified_source(path, source_sha256: str) -> dict[str, Any] | None:
    """The document at `path` once its bytes still hash to `source_sha256`."""
    raw = _read_bytes(path)
    if _hash_differs(raw, source_sha256):
        return None
    document = _json_bytes(raw)
    if not isinstance(document, dict):
        return None
    resolved = dict(document)
    resolved["_resolved_path"] = str(path)
    return resolved


# --- measured elastic release -----------------------------------------------


def _lookup_elastic_release_by_sha(source_sha256: str, video_sha256: str,
                                   n_frames: int, directory=None,
                                   ) -> list[dict[str, Any]] | None:
    """Resolve measured elastic release frames by content SHA256."""
    if not source_sha256 and not video_sha256:
        return None
    root = _evidence_dir(directory, "SENSETWIN_ELASTIC_EVIDENCE_DIR",
                         "elastic-evidence")
    index = _cached(_ELASTIC_SHA_CACHE, str(directory or "default"),
                    lambda: _elastic_index(root))
    hit = _first_match(index, _elastic_probes(source_sha256, video_sha256,
                                              n_frames))
    return hit.get("events") if isinstance(hit, dict) else None


def _elastic_probes(source_sha256: str, video_sha256: str, n_frames: int,
                    ) -> tuple[str, str]:
    """Index keys to try, the measured source first."""
    return f"src:{source_sha256}:{int(n_frames)}", f"vid:{video_sha256}"


# --- fluid simulation traces ------------------------------------------------


def _lookup_fluid_sim_trace(canonical_root: Path, video_sha256: str,
                            source_sha256: str = "", audit_sha256: str = "",
                            extra_meta: dict[str, Any] | None = None,
                            ) -> dict[str, Any] | None:
    """Resolve a fluid trace by explicit `audit_path` or by content SHA256."""
    index = _cached(_FLUID_SHA_CACHE, str(canonical_root),
                    lambda: _fluid_index(canonical_root))
    probes = _fluid_probes(video_sha256, audit_sha256, source_sha256,
                           extra_meta)
    trace = _first_match(index, probes)
    audit = _merged_audit(_audit_document(extra_meta, audit_sha256), trace)
    return audit if audit is not None else trace


def _fluid_probes(video_sha256, audit_sha256, source_sha256,
                  extra_meta) -> tuple:
    """Content SHAs to try, motion metadata last."""
    meta = extra_meta if isinstance(extra_meta, dict) else {}
    motion = meta.get("motion_sha256")
    return video_sha256, audit_sha256, source_sha256, str(motion or "")


def _audit_document(extra_meta, audit_sha256: str):
    """The document an explicit `audit_path` names, when its hash matches."""
    raw = _read_bytes(_audit_path(extra_meta))
    if _hash_differs(raw, audit_sha256):
        return None
    return _json_bytes(raw)


def _audit_path(extra_meta) -> Path | None:
    """The audit path an observation declares, when it is a readable file."""
    if not isinstance(extra_meta, dict):
        return None
    declared = extra_meta.get("audit_path")
    if not declared:
        return None
    path = Path(str(declared))
    return path if path.is_file() else None


def _merged_audit(document: Any, trace) -> dict[str, Any] | None:
    """An audit document merged over the indexed trace, its frames pinned."""
    frames = _audit_frames(document)
    if frames is None:
        return None
    merged = dict(trace) if isinstance(trace, dict) else {}
    merged.update(document)
    merged["audit_frames"] = frames
    return merged


def _audit_frames(document: Any):
    """The frame list an audit document carries."""
    if not isinstance(document, dict):
        return None
    frames = document.get("audit_frames") or document.get("frames")
    return frames if isinstance(frames, list) and frames else None


# --- authored arrival proxies -----------------------------------------------


@dataclass(frozen=True)
class _ProxyRequest:
    """Where an authored arrival proxy may be declared, resolved once."""

    video_sha256: str
    src_json_doc: dict[str, Any] | None
    extra_meta: dict[str, Any] | None
    row: dict[str, Any] | None
    arrival_root: Any


def _lookup_arrival_proxy_by_sha(video_sha256: str, src_json_doc=None,
                                 extra_meta=None, row=None, arrival_root=None,
                                 ):
    """Authored arrival proxies: inline declarations first, SHA index last."""
    request = _ProxyRequest(video_sha256, src_json_doc, extra_meta, row,
                            arrival_root)
    for source in _ARRIVAL_SOURCES:
        found = source(request)
        if found is not None:
            return found
    return None


def _proxy_row_inline(request: _ProxyRequest):
    """Proxy records declared directly on the row."""
    return _proxy_observations(_declared(request.row, "arrival_proxy"))


def _proxy_meta_inline(request: _ProxyRequest):
    """Proxy records declared in the driver metadata."""
    return _proxy_observations(_declared(request.extra_meta, "arrival_proxy"))


def _proxy_row_path(request: _ProxyRequest):
    """Proxy records in the file a row path names."""
    return _proxy_file(_declared(request.row, "arrival_proxy_path"))


def _proxy_meta_path(request: _ProxyRequest):
    """Proxy records in the file a metadata path names."""
    return _proxy_file(_declared(request.extra_meta, "arrival_proxy_path"))


def _proxy_indexed(request: _ProxyRequest):
    """Observation records from the SHA index of a proxy corpus folder."""
    root = _evidence_dir(request.arrival_root, "SENSETWIN_ARRIVAL_PROXY_ROOT",
                         "channel-release/receivers")
    if root is None:
        return None
    index = _cached(_ARRIVAL_SHA_CACHE, str(root.resolve()),
                    lambda: _arrival_index(root))
    return _first_match(index, _proxy_probes(request))


_ARRIVAL_SOURCES = (_proxy_row_inline, _proxy_meta_inline,
                    _proxy_row_path, _proxy_meta_path, _proxy_indexed)


def _proxy_payload_kind(payload) -> str | None:
    """Which payload shape an inline proxy value carries."""
    if isinstance(payload, dict):
        return "document"
    return "records" if isinstance(payload, list) else None


def _proxy_records(payload) -> list | None:
    """An inline observation list, an empty one counting as absent."""
    return payload or None


_PROXY_PAYLOADS = {"records": _proxy_records, "document": _document_records}


def _proxy_observations(payload):
    """Observation records of an inline proxy value, dispatched on its shape."""
    handler = _PROXY_PAYLOADS.get(_proxy_payload_kind(payload))
    return handler(payload) if handler is not None else None


def _proxy_file(declared) -> list | None:
    """Observation records of a proxy document named by a path."""
    if not declared:
        return None
    return _document_records(_json_document(Path(str(declared))))


def _declared(mapping, field: str):
    """One declared field of a row-like mapping, absent for other values."""
    return mapping.get(field) if isinstance(mapping, dict) else None


def _proxy_probes(request: _ProxyRequest) -> tuple[str, str, str]:
    """Index keys to try, the target video first."""
    doc = request.src_json_doc if isinstance(request.src_json_doc, dict) else {}
    return (_sha_key("target_video_sha256", request.video_sha256),
            _sha_key("positions_sha256", doc.get("positions_sha256")),
            _sha_key("target_video_sha256", _text(doc.get("video_sha256"))))
