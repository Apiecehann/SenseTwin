"""Pinned optional workbench asset sets (docs/03-assets §7).

Payloads retain upstream relative paths so USD references resolve offline.
"""

from __future__ import annotations
from sensetwin.paths import REPO_ROOT

import json
from pathlib import Path


def reference_specs():
    from sensetwin.assets.manifest import AssetFile, AssetSpec, Provenance

    result = {}
    for path in sorted((REPO_ROOT / "assets" / "sources").glob("*.json")):
        manifest = json.loads(path.read_text())
        for name, data in manifest["sets"].items():
            if name in result:
                raise ValueError(f"duplicate asset set {name!r} in {path}")
            result[name] = AssetSpec(
                name=name,
                provenance=Provenance.HTTPS,
                origin=manifest["repository"],
                files=tuple(AssetFile(**entry) for entry in data["files"]),
                root_layers=tuple(data.get("root_layers", ())),
                note=f"Source {manifest['repository']}@{manifest['commit']}; assets {manifest['asset_revision']}.",
            )
    return result
