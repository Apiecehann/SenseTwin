"""Comparison keeps policy outcomes and refuses unmatched trials."""
import json

import pytest

from tools.compare_galleries import compare_galleries
from visualization.gallery import write_gallery


def gallery(folder, seed, outcome, steps):
    folder.mkdir()
    (folder / "clip.mp4").write_bytes(b"fixture")
    write_gallery(folder, [dict(stem=f"seed-{seed}", seed=seed, outcome=outcome,
                               success=outcome == "success", steps=steps, files={"closeup": "clip.mp4"})],
                  title="fixture")
    (folder / "presentation.json").write_text(json.dumps({"source_spec_hash": "same", "fps": 30}))


def test_comparison_retains_policy_failure_and_uses_longer_reference_clock(tmp_path):
    policy, expert, out = (tmp_path / name for name in ("policy", "expert", "comparison"))
    gallery(policy, 7, "failed", 30)
    gallery(expert, 7, "success", 60)
    result = compare_galleries(policy, expert, out)
    row, = result["trials"]
    assert row["outcome"] == "failed" and result["counts"]["success"] == 0
    assert list(row["files"]) == ["expert", "policy"]
    assert row["files"]["policy"] == "../policy/clip.mp4"
    assert "2.00 s" in row["view_labels"]["expert"]


def test_comparison_refuses_a_different_seed_or_source_specification(tmp_path):
    policy, expert, out = (tmp_path / name for name in ("policy", "expert", "comparison"))
    gallery(policy, 7, "success", 30)
    gallery(expert, 8, "success", 30)
    with pytest.raises(ValueError, match="missing reference seed"):
        compare_galleries(policy, expert, out)
    (expert / "presentation.json").write_text(json.dumps({"source_spec_hash": "different", "fps": 30}))
    with pytest.raises(ValueError, match="same source task"):
        compare_galleries(policy, expert, out)
    assert not out.exists()
