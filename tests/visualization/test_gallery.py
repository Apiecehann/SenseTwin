"""The gallery: a trial's name and the page that shows a run's trials.

The claims worth testing here are the two that make a gallery useful rather than decorative: a name identifies the
*trial* (its seed and what happened to it, so two runs' seed 1043 are the same world) and the page groups the outcomes,
so the failures are together. Both are pure — entries in, a file out — which is why this file needs no codec, no
recording and no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visualization.gallery import (
    GALLERY_FILE,
    GALLERY_INDEX,
    OUTCOMES,
    PANEL_PART,
    outcome_of,
    trial_stem,
    write_gallery,
)


def _entry(seed: int | None, outcome: str, *, episode: int = 0, trial: int | None = None, panel: bool = True) -> dict:
    """Returns one gallery entry as the tool builds them: two views and, usually, a panel."""
    stem = trial_stem(seed, episode=episode, outcome=outcome)
    files = {"wrist": f"{stem}-wrist.mp4", "scene": f"{stem}-scene.mp4"}
    if panel:
        files[PANEL_PART] = f"{stem}-panel.mp4"
    return {
        "stem": stem,
        "outcome": outcome,
        "seed": seed,
        "trial": trial,
        "episode": episode,
        "env": 0,
        "steps": 300,
        "success": outcome == "success",
        "files": files,
        "bytes": {part: 1000 for part in files},
    }


def test_the_three_outcomes_are_a_success_a_miss_and_an_episode_that_ended_early() -> None:
    """Two ways to fail are two words: an episode cut off by a termination term is not one that ran out of time."""
    assert outcome_of(success=True) == "success"
    assert outcome_of(success=False) == "failed"
    assert outcome_of(success=False, terminated=True) == "error"
    assert OUTCOMES == ("success", "failed", "error"), "the page shows them in this order"
    assert outcome_of(success=True, terminated=True) == "success", "a success that terminated is a success"


def test_a_trial_is_named_by_its_seed_and_its_outcome() -> None:
    """The name identifies the layout: it is the seed the run recorded, and it sorts as the seeds do."""
    assert trial_stem(1043, episode=7, outcome="failed") == "seed-001043-failed"
    assert trial_stem(0, episode=0, outcome="success") == "seed-000000-success"
    assert trial_stem(1000000, episode=3, outcome="error") == "seed-1000000-error"

    with pytest.raises(ValueError, match="an outcome is one of"):
        trial_stem(1, episode=0, outcome="maybe")


def test_a_recording_without_seeds_is_named_by_episode_and_says_so() -> None:
    """Every recording written before a trial was a seed is in this state, and a name must not invent one."""
    assert trial_stem(None, episode=7, outcome="success") == "episode-000007-success"
    assert "episode" in trial_stem(None, episode=7, outcome="success")


def test_the_page_groups_the_outcomes_and_sorts_each_group_by_seed(tmp_path: Path) -> None:
    """The two questions a gallery answers are "what do the successes look like" and "what did the failures do"."""
    entries = [
        _entry(1002, "failed", episode=3),
        _entry(1000, "success", episode=1),
        _entry(1001, "error", episode=2),
        _entry(1003, "failed", episode=4),
    ]
    index = write_gallery(tmp_path, entries, title="a run", source="/somewhere/collect/recording.rrd")

    assert index["counts"] == {"success": 1, "failed": 2, "error": 1, "trials": 4}
    assert [entry["seed"] for entry in index["trials"]] == [1000, 1002, 1003, 1001], (
        "successes first, then the failures by seed, then the errors"
    )
    assert index["source"] == "/somewhere/collect/recording.rrd"

    written = json.loads((tmp_path / GALLERY_INDEX).read_text(encoding="utf-8"))
    assert written == index, "the index on disk is the index that was returned"

    page = (tmp_path / GALLERY_FILE).read_text(encoding="utf-8")
    assert page.index("<h2>success (1)</h2>") < page.index("<h2>failed (2)</h2>") < page.index("<h2>error (1)</h2>")
    assert page.index("seed-001000-success-panel.mp4") < page.index("seed-001002-failed-panel.mp4")
    assert page.count("<video ") == 4, "one panel per trial, and no per-view video beside a panel that exists"
    assert "4 trial(s): 1 success, 2 failed, 1 error" in page


def test_a_trial_without_a_panel_shows_its_views_and_says_how_big_they_are(tmp_path: Path) -> None:
    """One view is not a panel, so a page that insisted on one would show nothing for such a run."""
    index = write_gallery(tmp_path, [_entry(7, "failed", panel=False)], title="a run")

    page = (tmp_path / GALLERY_FILE).read_text(encoding="utf-8")
    assert "seed-000007-failed-wrist.mp4" in page and "seed-000007-failed-scene.mp4" in page
    assert "panel" not in page
    assert "0.00 MB" in page, "the page says how big the file it points at is"
    assert index["trials"][0]["files"] == {
        "wrist": "seed-000007-failed-wrist.mp4",
        "scene": "seed-000007-failed-scene.mp4",
    }


def test_a_page_that_would_point_at_nothing_is_refused(tmp_path: Path) -> None:
    """The name of a file that is not there is the one way a gallery can be worse than no gallery."""
    with pytest.raises(ValueError, match="not a directory"):
        write_gallery(tmp_path / "nowhere", [_entry(1, "success")], title="a run")

    with pytest.raises(ValueError, match="names no video"):
        write_gallery(tmp_path, [{"stem": "seed-000001-success", "outcome": "success", "seed": 1}], title="a run")

    with pytest.raises(ValueError, match="an entry's outcome is one of"):
        write_gallery(tmp_path, [{"outcome": "nearly", "files": {"wrist": "w.mp4"}}], title="a run")


def test_a_caption_names_the_seed_the_steps_and_the_world_and_a_note_is_carried(tmp_path: Path) -> None:
    """A video of an unlabelled trial is a video of nothing in particular: the caption is what makes it evidence."""
    note = "12 episode(s) ran in a world this recording did not keep frames for (0..0), so they are not here"
    index = write_gallery(tmp_path, [_entry(1043, "error", trial=17)], title="a run", note=note)

    page = (tmp_path / GALLERY_FILE).read_text(encoding="utf-8")
    assert "seed 1043 (trial 17) — 300 step(s), environment 0" in page
    assert note in page
    assert index["note"] == note
    assert index["trials"][0]["trial"] == 17


def test_the_title_is_escaped_because_it_can_come_from_a_task_name(tmp_path: Path) -> None:
    """A page is HTML: a name with a bracket in it is text and not markup."""
    write_gallery(tmp_path, [_entry(1, "success")], title="run <script>alert(1)</script>")

    page = (tmp_path / GALLERY_FILE).read_text(encoding="utf-8")
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
