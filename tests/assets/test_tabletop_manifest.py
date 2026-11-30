"""The curated collection uses immutable, licensed public-source payloads."""
import json
from pathlib import Path
from assets.manifest import get_spec


def test_tabletop_source_provenance_and_file_checksums():
    manifest = json.loads(Path("assets/sources/tabletop.json").read_text())
    assert manifest["license"] == "CC0-1.0"
    assert len(manifest["sets"]) == 14
    assert sum(bool(row["root_layers"]) for row in manifest["sets"].values()) == 6
    for name, row in manifest["sets"].items():
        assert row["source_page"].startswith(("https://polyhaven.com/a/", "https://ambientcg.com/view"))
        assert row["license"] == "CC0-1.0"
        spec = get_spec(name)
        assert spec.files
        assert all(file.size > 0 and len(file.sha256) == 64 for file in spec.files)
        assert all(file.source_url.startswith("https://") for file in spec.files)
