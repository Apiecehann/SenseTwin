"""D05/D07/D08 must have matched visual mesh, depth and camera evidence."""

import json
import os
from pathlib import Path

import h5py
import pytest

from sensetwin.envs.sim2real_bench.multimodal.visual_assets import (
    FIDELITY, SUBJECTS, check_visual, visual_asset, visual_hash,
)


@pytest.mark.parametrize("code", sorted(SUBJECTS))
def test_no_silent_collision_fallback(tmp_path, code):
    with pytest.raises(ValueError, match="Missing or changed"):
        visual_asset(tmp_path, code)
    asset = tmp_path / "geometry/visuals" / f"{code}.mesh.gz"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"wrong visual bundle")
    with pytest.raises(ValueError, match="Missing or changed"):
        visual_asset(tmp_path, code)

    valid = dict(fidelity=FIDELITY, depth_samples=1, visual_sha256=visual_hash(code),
                 meshes=1, maps=1, triangles=1, colored_vertices=1)
    check_visual(code, valid)
    for edit in (dict(fidelity="collision_geometry"), dict(visual_sha256=""), dict(maps=0),
                 dict(depth_samples=4), dict(triangles=0)):
        with pytest.raises(ValueError, match="unverified"):
            check_visual(code, {**valid, **edit})
    if code == "D05":
        with pytest.raises(ValueError, match="unverified"):
            check_visual(code, dict(valid, colored_vertices=0))


@pytest.mark.skipif(not os.getenv("SENSETWIN_VISUAL_INSPECT"), reason="requires visual RGB-D pilots")
@pytest.mark.parametrize("code", sorted(SUBJECTS))
def test_mesh_receipt_and_archive(code):
    base = Path(os.environ["SENSETWIN_VISUAL_INSPECT"])
    documents = sorted((base / "progress").glob(code + "*.json"))
    assert documents
    for path in documents:
        record = json.loads(path.read_text())
        assert record["stage"] == "pilot_readback" and record["expert"]["passed"]
        raw = base / record["raw"]
        name, = record["episodes"]
        item = record["episodes"][name]
        assert item["loadable"] and item["modality_requirement"] == "geometry_only"
        assert item["render"]["max_q_error"] <= 1e-7
        marker = "rose.source.json" if code == "D05" else "piper.source.json"
        receipt = json.loads((raw / marker).read_text())
        assert receipt["inputs"][code + ".mesh.gz"] == visual_hash(code)
        assert {"subjects.py", "subjects.vert", "subjects.frag"} <= receipt["inputs"].keys()
        with h5py.File(base / "shards" / f"{code}-{name}.h5") as f:
            meta = json.loads(f.attrs["manifest"])
            assert meta["source"]["evidence"][marker] == record["inventory"][marker]["sha256"]
            assert meta["render"] == item["render"]
            check_visual(code, meta["render"])
            assert len(f["episode_0000/action"]) == item["frames"]
