"""SHA-addressed evidence caches and lookups."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .evidence_paths import _contact_mechanisms_root


_ADAPTER_CACHE: dict[str, Any] = {}

_FLUID_SHA_CACHE: dict[str, dict[str, dict[str, Any]]] = {}

_SOURCE_SHA_CACHE: dict[str, dict[str, Path]] = {}

_ELASTIC_SHA_CACHE: dict[str, dict[str, dict[str, Any]]] = {}

_ARRIVAL_SHA_CACHE: dict[str, dict[str, list[dict[str, Any]]]] = {}

def _lookup_source_json_by_sha(canonical_root: Path, source_sha256: str) -> dict[str, Any] | None:
    """Resolve `variant.json` or `*_trajectory.json` purely by `physical_source_sha256` (zero task-ID / variant / video_sha dependency)."""
    if not source_sha256:
        return None
    ck = str(canonical_root)

    def _scan_sources() -> dict[str, Path]:
        smap: dict[str, Path] = {}
        roots = [canonical_root]
        base = _contact_mechanisms_root()
        if base is not None:
            def_can = base / "channel-release/verified-simulation"
            if def_can.is_dir() and def_can != canonical_root:
                roots.append(def_can)
        for rt in roots:
            for pat in ("*.json", "*/*.json", "*/*/*.json", "*/*/evidence/*.json"):
                for jp in rt.glob(pat):
                    if jp.is_file():
                        try:
                            h = hashlib.sha256(jp.read_bytes()).hexdigest()
                            smap.setdefault(h, jp)
                        except Exception:
                            pass
        return smap

    if ck not in _SOURCE_SHA_CACHE or source_sha256 not in _SOURCE_SHA_CACHE[ck]:
        _SOURCE_SHA_CACHE[ck] = _scan_sources()
    hit = _SOURCE_SHA_CACHE[ck].get(source_sha256)
    if hit is not None and hit.is_file():
        try:
            raw = hit.read_bytes()
            if hashlib.sha256(raw).hexdigest() != source_sha256:
                _SOURCE_SHA_CACHE[ck] = _scan_sources()
                hit = _SOURCE_SHA_CACHE[ck].get(source_sha256)
                raw = hit.read_bytes() if (hit is not None and hit.is_file()) else None
            if hit is None or raw is None or hashlib.sha256(raw).hexdigest() != source_sha256:
                return None
            doc = json.loads(raw.decode("utf-8"))
            if isinstance(doc, dict):
                doc = dict(doc)
                doc["_resolved_path"] = str(hit)
                return doc
        except Exception:
            return None
    return None

def _lookup_elastic_release_by_sha(source_sha256: str, video_sha256: str, n_frames: int, directory=None) -> list[dict[str, Any]] | None:
    """Resolve measured elastic release frames (`cantilever_pluck` / `spring_button`) by content SHA256."""
    if not source_sha256 and not video_sha256:
        return None
    ck = str(directory or "default")
    if ck not in _ELASTIC_SHA_CACHE:
        emap: dict[str, dict[str, Any]] = {}
        el_dir: Path | None = Path(directory) if directory else None
        if el_dir is None:
            env_el = os.environ.get("SENSETWIN_ELASTIC_EVIDENCE_DIR")
            if env_el:
                el_dir = Path(env_el)
            else:
                base = _contact_mechanisms_root()
                el_dir = (base / "elastic-evidence") if base is not None else None
        if el_dir is not None and el_dir.is_dir():
            for ep in el_dir.glob("*.json"):
                try:
                    d = json.loads(ep.read_text(encoding="utf-8"))
                    if isinstance(d, dict) and isinstance(d.get("events"), list):
                        if d.get("source_sha256") and d.get("frames") is not None:
                            emap[f"src:{d['source_sha256']}:{int(d['frames'])}"] = d
                        if d.get("video_sha256"):
                            emap[f"vid:{d['video_sha256']}"] = d
                except Exception:
                    pass
        _ELASTIC_SHA_CACHE[ck] = emap
    emap = _ELASTIC_SHA_CACHE[ck]
    hit = emap.get(f"src:{source_sha256}:{int(n_frames)}") or emap.get(f"vid:{video_sha256}")
    return hit.get("events") if isinstance(hit, dict) else None

def _lookup_arrival_proxy_by_sha(
    video_sha256: str,
    src_json_doc: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    row: dict[str, Any] | None = None,
    arrival_root=None,
) -> list[dict[str, Any]] | None:
    for direct_cand in (
        row.get("arrival_proxy") if isinstance(row, dict) else None,
        extra_meta.get("arrival_proxy") if isinstance(extra_meta, dict) else None,
    ):
        if isinstance(direct_cand, list) and direct_cand:
            return direct_cand
        if isinstance(direct_cand, dict) and isinstance(direct_cand.get("observations"), list):
            return direct_cand["observations"]
    for path_cand in (
        row.get("arrival_proxy_path") if isinstance(row, dict) else None,
        extra_meta.get("arrival_proxy_path") if isinstance(extra_meta, dict) else None,
    ):
        if path_cand:
            ap_ex = Path(str(path_cand))
            if ap_ex.is_file():
                try:
                    dex = json.loads(ap_ex.read_text(encoding="utf-8"))
                    if isinstance(dex, dict) and isinstance(dex.get("observations"), list):
                        return dex["observations"]
                except Exception:
                    pass
    arr_dir: Path | None = Path(arrival_root) if arrival_root else None
    if arr_dir is None:
        env_arr = os.environ.get("SENSETWIN_ARRIVAL_PROXY_ROOT")
        if env_arr:
            arr_dir = Path(env_arr)
        else:
            base = _contact_mechanisms_root()
            arr_dir = (base / "channel-release/receivers") if base is not None else None
    if arr_dir is None:
        return None
    ck = str(arr_dir.resolve())
    if ck not in _ARRIVAL_SHA_CACHE:
        amap: dict[str, list[dict[str, Any]]] = {}
        if arr_dir.is_dir():
            for ap in arr_dir.glob("*/arrival_proxy.json"):
                try:
                    d = json.loads(ap.read_text(encoding="utf-8"))
                    if isinstance(d, dict) and isinstance(d.get("observations"), list):
                        for hk in ("positions_sha256", "target_video_sha256"):
                            if d.get(hk):
                                amap.setdefault(f"{hk}:{d[hk]}", d["observations"])
                except Exception:
                    pass
        _ARRIVAL_SHA_CACHE[ck] = amap
    amap = _ARRIVAL_SHA_CACHE[ck]
    if video_sha256 and f"target_video_sha256:{video_sha256}" in amap:
        return amap[f"target_video_sha256:{video_sha256}"]
    if isinstance(src_json_doc, dict):
        if src_json_doc.get("positions_sha256"):
            hit_p = amap.get(f"positions_sha256:{src_json_doc['positions_sha256']}")
            if hit_p is not None:
                return hit_p
        if isinstance(src_json_doc.get("video_sha256"), str) and src_json_doc["video_sha256"]:
            hit_sv = amap.get(f"target_video_sha256:{src_json_doc['video_sha256']}")
            if hit_sv is not None:
                return hit_sv
    return None

def _lookup_fluid_sim_trace(
    canonical_root: Path,
    video_sha256: str,
    source_sha256: str = "",
    audit_sha256: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve 3D PBF/APIC fluid simulation trace purely by explicit `audit_path` or content SHA256."""
    cache_key = str(canonical_root)
    if cache_key not in _FLUID_SHA_CACHE:
        sha_map: dict[str, dict[str, Any]] = {}
        candidates = [canonical_root / "sim_traces/p67_real_sim.json"]
        base = _contact_mechanisms_root()
        if base is not None:
            candidates.insert(0, base / "channel-release/verified-simulation/sim_traces/p67_real_sim.json")
        for p in candidates:
            if p.is_file():
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(doc, dict):
                        for fam_recs in doc.values():
                            if isinstance(fam_recs, dict):
                                for tr in fam_recs.values():
                                    if isinstance(tr, dict):
                                        for hk in ("audit_sha256", "source_sha256", "physical_source_sha256", "video_sha256", "motion_sha256"):
                                            if tr.get(hk):
                                                sha_map.setdefault(str(tr[hk]), tr)
                except Exception:
                    pass
        _FLUID_SHA_CACHE[cache_key] = sha_map
    smap = _FLUID_SHA_CACHE[cache_key]
    motion_sha = str(extra_meta.get("motion_sha256") or "") if isinstance(extra_meta, dict) else ""
    indexed = (
        (smap.get(video_sha256) if video_sha256 else None)
        or (smap.get(audit_sha256) if audit_sha256 else None)
        or (smap.get(source_sha256) if source_sha256 else None)
        or (smap.get(motion_sha) if motion_sha else None)
    )
    if isinstance(extra_meta, dict) and extra_meta.get("audit_path"):
        ap = Path(str(extra_meta["audit_path"]))
        if ap.is_file():
            try:
                raw_bytes = ap.read_bytes()
                if audit_sha256 and hashlib.sha256(raw_bytes).hexdigest() != audit_sha256:
                    pass
                else:
                    adoc = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(adoc, dict):
                        af = adoc.get("audit_frames") or adoc.get("frames")
                        if isinstance(af, list) and af:
                            out_doc = dict(indexed) if isinstance(indexed, dict) else {}
                            out_doc.update(adoc)
                            out_doc["audit_frames"] = af
                            return out_doc
            except Exception:
                pass
    return indexed
