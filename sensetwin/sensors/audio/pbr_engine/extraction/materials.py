"""Contact material document merging."""
from __future__ import annotations

from typing import Any


def _deep_merge_contact_materials(base: dict | None, override: dict | None) -> dict[str, dict[str, Any]]:
    """Merge contact_materials per selector and per property so partial overrides preserve base fields."""
    merged: dict[str, dict[str, Any]] = {}
    for src in (base, override):
        if not isinstance(src, dict):
            continue
        for sel, props in src.items():
            if isinstance(props, dict):
                cur = dict(merged.get(sel) or {})
                cur.update(props)
                merged[sel] = cur
    return merged
