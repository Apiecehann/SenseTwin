"""SHA-addressed maps of the evidence corpora."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .evidence_io import (
    _folder_documents,
    _hex_digest,
    _json_records,
    _read_bytes,
)
from .evidence_paths import _contact_mechanisms_root


# --- measured source documents ----------------------------------------------

_SOURCE_PATTERNS = ("*.json", "*/*.json", "*/*/*.json", "*/*/evidence/*.json")
_SOURCE_CORPUS = "channel-release/verified-simulation"


def _source_index(canonical_root: Path) -> dict[str, Path]:
    """Content hash to file, for every JSON document under the source roots."""
    index: dict[str, Path] = {}
    for path in _source_documents(canonical_root):
        digest = _hex_digest(_read_bytes(path))
        if digest is not None:
            index.setdefault(digest, path)
    return index


def _source_documents(canonical_root: Path) -> list[Path]:
    """Every JSON file a source scan visits, in scan order."""
    return [path
            for root in _source_roots(canonical_root)
            for pattern in _SOURCE_PATTERNS
            for path in root.glob(pattern)]


def _source_roots(canonical_root: Path) -> list[Path]:
    """The requested root plus the shared corpus when distinct from it."""
    base = _contact_mechanisms_root()
    if base is None:
        return [canonical_root]
    default = base / _SOURCE_CORPUS
    if _distinct_folder(default, canonical_root):
        return [canonical_root, default]
    return [canonical_root]


def _distinct_folder(path: Path, other: Path) -> bool:
    """True when `path` is an existing folder other than `other`."""
    return path.is_dir() and path != other


# --- measured elastic release -----------------------------------------------

_ELASTIC_KEYS = (("src", "source_sha256", "frames"),
                 ("vid", "video_sha256", None))


def _elastic_index(root) -> dict[str, Any]:
    """Declared keys of every elastic-evidence document in a folder."""
    index: dict[str, Any] = {}
    for _, document in _json_records(_folder_documents(root)):
        index.update(_elastic_entries(document))
    return index


def _elastic_entries(document: Any) -> dict[str, Any]:
    """Declared keys one elastic-evidence document is filed under."""
    if _elastic_events(document) is None:
        return {}
    return _elastic_keys(document)


def _elastic_events(document: Any):
    """The event list an elastic-evidence document carries."""
    events = document.get("events") if isinstance(document, dict) else None
    return events if isinstance(events, list) else None


def _elastic_keys(document: dict) -> dict[str, Any]:
    """Every declared key of one document, none of them when it is malformed."""
    try:
        return _declared_elastic_keys(document)
    except Exception:
        return {}


def _declared_elastic_keys(document: dict) -> dict[str, Any]:
    """The source and video keys a document declares without error."""
    keys: dict[str, Any] = {}
    for prefix, field, count in _ELASTIC_KEYS:
        key = _elastic_key(prefix, document, field, count)
        if key:
            keys[key] = document
    return keys


def _elastic_key(prefix: str, document: dict, field: str,
                 count: str | None) -> str:
    """One index key, blank when the document omits the declaring field."""
    if not document.get(field):
        return ""
    if count is None:
        return f"{prefix}:{document[field]}"
    if document.get(count) is None:
        return ""
    return f"{prefix}:{document[field]}:{int(document[count])}"


# --- fluid simulation traces ------------------------------------------------

_FLUID_TRACE = "sim_traces/p67_real_sim.json"
_FLUID_CORPUS = "channel-release/verified-simulation"
_FLUID_SHA_FIELDS = ("audit_sha256", "source_sha256", "physical_source_sha256",
                     "video_sha256", "motion_sha256")


def _fluid_index(canonical_root: Path) -> dict[str, dict[str, Any]]:
    """Content SHA to trace record, for every readable trace file."""
    index: dict[str, dict[str, Any]] = {}
    for _, document in _json_records(_fluid_candidates(canonical_root)):
        for key, trace in _fluid_entries(document).items():
            index.setdefault(key, trace)
    return index


def _fluid_candidates(canonical_root: Path) -> list[Path]:
    """Trace files to index, the shared corpus first."""
    candidates = [canonical_root / _FLUID_TRACE]
    base = _contact_mechanisms_root()
    if base is None:
        return candidates
    return [base / _FLUID_CORPUS / _FLUID_TRACE, *candidates]


def _fluid_entries(document: Any) -> dict[str, dict[str, Any]]:
    """Content SHA to trace record, the first declaration winning."""
    entries: dict[str, dict[str, Any]] = {}
    for trace in _trace_records(document):
        for key in _trace_keys(trace):
            entries.setdefault(key, trace)
    return entries


def _trace_records(document: Any) -> list[dict]:
    """Every trace record nested under a family record."""
    traces: list[dict] = []
    for family in _family_records(document):
        traces.extend(trace for trace in family.values()
                      if isinstance(trace, dict))
    return traces


def _family_records(document: Any) -> list[dict]:
    """The per-family record mappings of one trace document."""
    if not isinstance(document, dict):
        return []
    return [value for value in document.values() if isinstance(value, dict)]


def _trace_keys(trace: dict) -> list[str]:
    """The content SHAs one trace record declares."""
    return [str(trace[field]) for field in _FLUID_SHA_FIELDS
            if trace.get(field)]


# --- authored arrival proxies -----------------------------------------------

_PROXY_INDEX_PATTERN = "*/arrival_proxy.json"


def _arrival_index(root: Path) -> dict[str, list]:
    """Declared SHA to observation records, for every proxy in a folder."""
    index: dict[str, list] = {}
    for _, document in _json_records(root.glob(_PROXY_INDEX_PATTERN)):
        for key, records in _arrival_entries(document).items():
            index.setdefault(key, records)
    return index


def _arrival_entries(document: Any) -> dict[str, list]:
    """Declared SHA to observation records for one proxy document."""
    records = _document_records(document)
    if records is None:
        return {}
    return {_sha_key(field, document[field]): records
            for field in ("positions_sha256", "target_video_sha256")
            if document.get(field)}


def _document_records(payload) -> list | None:
    """The observation list a proxy document carries, if it carries one."""
    if not isinstance(payload, dict):
        return None
    records = payload.get("observations")
    return records if isinstance(records, list) else None


# --- index probing ----------------------------------------------------------


def _first_match(index, keys):
    """The payload of the first probe key the index carries."""
    for key in keys:
        if key and key in index:
            return index[key]
    return None


def _sha_key(field: str, value) -> str:
    """The index key a declared SHA field and value form, blank when absent."""
    return f"{field}:{value}" if value else ""


def _text(value) -> str:
    """A declared digest as text, non-string values counting as absent."""
    return value if isinstance(value, str) else ""
