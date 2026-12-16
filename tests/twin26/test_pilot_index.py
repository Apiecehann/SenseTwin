"""Coverage and failure isolation in the selected whole-arm index."""

import os
from pathlib import Path
import pytest

from scripts.index_twin26_pilot import selections, under, build, check_episode, read


def test_separate_profiles_and_restricted_modes():
    assert selections("O03") == selections("O04") == []
    assert selections("D04") == ["D04-glide96"]
    assert selections("T05") == ["T05-pad"]
    assert selections("A03") == ["A03-arm", "A03-1-arm"]
    assert selections("A01") == ["A01-arm"]
    assert selections("D01") == ["D01"]


def test_pilot_paths_cannot_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    file = tmp_path / "outside"
    file.touch()
    with pytest.raises(ValueError):
        under(root, "../outside")
    with pytest.raises(ValueError):
        under(root, str(file))


@pytest.mark.skipif(not os.environ.get("SENSETWIN_INDEX_INSPECT"), reason="requires tx8 complete review")
def test_whole_arm_index():
    root = Path(os.environ["SENSETWIN_INDEX_INSPECT"])
    review = root / "pour-review"
    current = build(review, root)
    assert current == read(review / "pilot-index.json")
    assert not current["training_admitted"]
    assert current["whole_arm_tasks"] == 24 and current["archives"] == 28
    assert current["frames"] == 20006 and current["points"] == 40972288
    assert len(current["tasks"]) == 26
    for code, task in current["tasks"].items():
        assert bool(task["trajectories"]) == (code not in ("O03", "O04"))
    entry = read(review / "progress/A01-arm.json")["episodes"]["case000"]
    for bad in (
        dict(training_admitted=True),
        dict(loadable=False),
        dict(contacts={}),
        dict(preview={"source_sha256": "mismatch"}),
    ):
        with pytest.raises(ValueError):
            check_episode({**entry, **bad}, "A01", "A01-Continuous", 0, current["lock_sha256"])
