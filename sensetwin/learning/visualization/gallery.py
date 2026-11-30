"""Module 07 — a run's trials as videos a person can look through, named by seed and by outcome.

A recording holds every control step of a run and the frames its task's cameras saw (`docs/11-recording`), and
``tools/video_from_recording.py`` writes the videos — one per view plus a side-by-side panel. One video of the whole run
is the right answer for *a* run and the wrong one for a **collection** or an **evaluation**, which are dozens or hundreds
of trials a few seconds long each: what a person wants there is not one 22-second video of the first world but the
trials, named so that "the one that failed on seed 1043" is a file they can open, and sorted so that the failures are
together.

This module is that naming and that page, and it is deliberately pure: it is handed the names of files that exist and
writes an index of them, and it never reads a recording, a frame or a directory — ``tools/video_from_recording.py`` is
what walks the file. So the naming and the page are testable without a codec, a recording or a GPU.

**A trial's name is its seed and its outcome**: ``seed-001043-failed-panel.mp4``. The seed identifies the layout, because
a trial *is* its seed (`runtime.trials`: the plan's trial ``i`` is seeded ``S + i``), so two runs that reached the same
seed hold the same world and a video can be compared with another run's by its name alone. The outcome is the three-way
word an episode's own flags give:

* **success** — the task's own predicate latched;
* **failed** — the episode used its whole horizon and did not;
* **error** — the episode ended *early*, on a termination term rather than on the horizon: for this task the object
  leaving the workspace, which is a different failure from running out of time and is the one to look at first.

Six digits of padding, so that a directory listing sorts the way the seeds do.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "GALLERY_FILE",
    "GALLERY_INDEX",
    "OUTCOMES",
    "PANEL_PART",
    "outcome_of",
    "trial_stem",
    "write_gallery",
]

OUTCOMES: tuple[str, ...] = ("success", "failed", "error")
"""The three words a trial's name can carry, in the order the page shows them [-].

Successes first because they are what a collection is for, then failures, then errors: an error is an episode that ended
early, and an episode that ends early is the one worth watching.
"""

PANEL_PART: str = "panel"
"""The part name of a trial's side-by-side video, as a gallery entry spells it [-]. A view's part is its own name."""

GALLERY_FILE: str = "gallery.html"
"""The page that shows every trial of a run, written beside the videos."""

GALLERY_INDEX: str = "gallery.json"
"""The same list as data: one object per trial, so a script can read what a person looks at."""


def outcome_of(*, success: bool, terminated: bool = False) -> str:
    """Returns the word an episode's flags give it.

    Args:
        success: Whether the task's own predicate latched.
        terminated: Whether a termination term ended the episode before its horizon. Nothing else makes an episode end
            early, so ``terminated`` and "ran out of time" are the two ways a non-success ends.

    Returns:
        One of :data:`OUTCOMES`.
    """
    if success:
        return "success"
    return "error" if terminated else "failed"


def trial_stem(seed: int | None, *, episode: int, outcome: str) -> str:
    """Returns what one trial's videos are named before the part.

    A trial is named by its **seed** and its outcome, which is what makes the name identify the world rather than the
    run that happened to write it. A recording whose episodes carry no seed — every one written before a trial was a
    seed — is named by the episode number instead, and says so: a video named ``episode-000007`` is a video nobody can
    claim is seed 7.

    Args:
        seed: The trial's seed, or ``None`` when the recording does not carry one.
        episode: The episode's index in the recording [-], used when there is no seed and needed anyway to keep two
            trials with the same outcome apart in the index.
        outcome: One of :data:`OUTCOMES`.

    Returns:
        The stem, e.g. ``"seed-001043-failed"`` or ``"episode-000007-failed"``.

    Raises:
        ValueError: If the outcome is not one of :data:`OUTCOMES`, which would be a file name that lies about what
            happened.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"an outcome is one of {list(OUTCOMES)}; got {outcome!r}")
    if seed is None:
        return f"episode-{int(episode):06d}-{outcome}"
    return f"seed-{int(seed):06d}-{outcome}"


def write_gallery(
    out: str | Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    title: str,
    note: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Writes the page that shows a run's trials, and the index behind it.

    The entries are grouped by outcome and sorted by seed inside each group, because the two questions this page exists
    to answer are "what do the successes look like" and "what did the failures do" — and a listing in the order episodes
    happened to close answers neither.

    Args:
        out: Directory the videos are in; the page and the index are written into it. It must exist, because a page
            that points at nothing is worse than no page.
        entries: One mapping per trial: ``stem``, ``outcome``, ``seed`` (or ``None``), ``episode``, ``env``, ``steps``,
            ``success`` (or ``None`` when the recording does not say), and ``files`` — part name to file name, one entry
            per video that was written, with ``bytes`` beside it if the caller measured it.
        title: What the page is called, e.g. "collection: OSL-CubePlate-Franka-Warp-v0".
        note: A line under the title, for what the page cannot show — episodes whose world the recording did not keep,
            or a run whose episodes carry no seed. ``None`` for no note.
        source: What the videos were made from, e.g. the recording's path, recorded in the index. ``None`` for a caller
            that has no file to name.

    Returns:
        The index that was written: the title, the note, one count per outcome, and the entries in the order the page
        shows them.

    Raises:
        ValueError: If the directory does not exist, an entry's outcome is not one of :data:`OUTCOMES`, or an entry has
            no file to point at.
    """
    directory = Path(out)
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a directory to write a gallery into; the videos have to exist first")
    checked = [_checked(entry) for entry in entries]
    ordered = sorted(checked, key=lambda entry: (OUTCOMES.index(entry["outcome"]), entry["seed"] is None, entry["seed"] or 0, entry["episode"]))
    counts = {outcome: sum(1 for entry in ordered if entry["outcome"] == outcome) for outcome in OUTCOMES}
    index = {
        "title": title,
        "note": note,
        "source": None if source is None else str(source),
        "counts": {**counts, "trials": len(ordered)},
        "trials": ordered,
    }
    (directory / GALLERY_INDEX).write_text(json.dumps(index, indent=2), encoding="utf-8")
    (directory / GALLERY_FILE).write_text(_page(index), encoding="utf-8")
    return index


def _checked(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Returns one entry with its fields validated and its numbers made plain.

    Raises:
        ValueError: If the outcome is not one of :data:`OUTCOMES` or the entry names no file, which are the two ways a
            page can point at something that is not there.
    """
    outcome = str(entry.get("outcome", ""))
    if outcome not in OUTCOMES:
        raise ValueError(f"an entry's outcome is one of {list(OUTCOMES)}; got {outcome!r}")
    files = {str(part): str(name) for part, name in dict(entry.get("files") or {}).items()}
    if not files:
        raise ValueError(f"the entry for {entry.get('stem')!r} names no video, so there is nothing to show")
    seed = entry.get("seed")
    return {
        "stem": str(entry.get("stem", "")),
        "outcome": outcome,
        "seed": None if seed is None else int(seed),
        "trial": None if entry.get("trial") is None else int(entry["trial"]),
        "episode": int(entry.get("episode", 0)),
        "env": int(entry.get("env", 0)),
        "steps": int(entry.get("steps", 0)),
        "success": None if entry.get("success") is None else bool(entry["success"]),
        "files": files,
        "fps": float(entry["fps"]) if entry.get("fps") else None,
        "posters": {str(k): str(v) for k, v in dict(entry.get("posters") or {}).items()},
        "view_labels": {str(k): str(v) for k, v in dict(entry.get("view_labels") or {}).items()},
        "bytes": {str(part): int(size) for part, size in dict(entry.get("bytes") or {}).items()},
    }


def _caption(entry: Mapping[str, Any]) -> str:
    """Returns one trial's caption: its seed, what it took and where it ran."""
    who = f"seed {entry['seed']}" if entry["seed"] is not None else f"episode {entry['episode']}"
    if entry["trial"] is not None:
        who += f" (trial {entry['trial']})"
    return f"{who} — {entry['steps']} step(s), environment {entry['env']}"


def _figure(entry: Mapping[str, Any]) -> str:
    from sensetwin.learning.visualization.gallery_page import figure
    return figure(entry, _caption(entry))


def _page(index: Mapping[str, Any]) -> str:
    from sensetwin.learning.visualization.gallery_page import page
    return page(index, OUTCOMES, _caption)
