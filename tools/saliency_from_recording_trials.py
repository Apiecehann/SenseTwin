"""What a recording holds as trials, and which rows of one get a picture: the checkpoint it names, the seeds it closed.

A recording answers "which trials are there" and "which rows of one" out of its own file, so these functions read the
recording, a checkpoint's own action vocabulary and nothing else. They are separate from the attribution that consumes
them so that "which rows" can be asked -- and refused, by name -- before a model is loaded, which is the difference
between a refusal and a directory walk over a checkpoint nobody asked for.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from recording import RecordingError
from runtime.diagnostics import PLAN_PREFIX
from visualization.gallery import outcome_of, trial_stem


CURSOR_CHANNEL: str = f"{PLAN_PREFIX}/cursor"
"""The plan diagnostic's cursor, spelled the way the runtime spells it [-].

It holds the **index of the chunk the row's action came from**, so a row that carries a zero is one where the model was
asked for a chunk and read exactly this frame (`runtime.diagnostics.read_plan`). ``SCOPE_RECORDED``: only the environment
whose frames a run kept has one, which is why the tool reports it for that environment alone.
"""


def checkpoint_of(recording: Any) -> Path:
    """Returns the checkpoint the run that wrote this recording loaded.

    The recording's own identity carries it, because a run writes its identity into the file it writes everything else
    into (`recording.schema.RUN_IDENTITY`); ``run.json`` beside the recording is the same document and is read as the
    fallback for a recording written before the identity carried a checkpoint. Nothing is *searched for*: a checkpoint
    the recording does not name is a checkpoint this tool cannot claim is the one that ran, and a ``policy.pt`` found by
    globbing the directory could be a different epoch's.

    Args:
        recording: The read recording.

    Returns:
        The path, resolved against the repository root when it is relative — which is how a run records it, so that a
        run directory can be moved and its own record still says where its weights were.

    Raises:
        RecordingError: If neither the recording nor its directory names a checkpoint, or the file is not there.
    """
    named = recording.identity.get("checkpoint")
    if not named:
        beside = recording.path.parent / "run.json"
        if beside.exists():
            try:
                named = json.loads(beside.read_text(encoding="utf-8")).get("checkpoint")
            except json.JSONDecodeError as exc:
                raise RecordingError(f"{beside} is not JSON, so this run's checkpoint cannot be read from it: {exc}")
    if not named:
        raise RecordingError(
            f"{recording.path} does not name the checkpoint it ran and no run.json beside it does either; a recording "
            f"of a run that loaded a model carries its path in its own identity, and one that did not is a run whose "
            f"frames no model's weights can be attributed to"
        )
    candidates = [Path(named)] if Path(named).is_absolute() else [Path(named),
                                                                 Path(__file__).resolve().parents[1] / named]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise RecordingError(
        f"this recording ran the checkpoint {named!r} and there is no file there; a checkpoint that has been moved "
        f"cannot be attributed to the frames it produced"
    )


def trials_of(recording: Any) -> list[dict[str, Any]]:
    """Returns every closed episode of a recording as a trial, in the order they closed.

    Args:
        recording: The read recording.

    Returns:
        One entry per episode: its seed, its trial index, the environment it ran in, how long it was, its outcome, and
        the rows it claims. A recording whose episodes carry no seed — every one written before a trial was a seed — has
        ``None`` there and its episode index instead, which is what a name falls back to.
    """
    out = []
    for event in recording.events:
        seed = event.extra.get("seed")
        trial = event.extra.get("trial")
        outcome = outcome_of(success=event.success, terminated=bool(event.extra.get("terminated", False)))
        out.append(
            {
                "seed": None if seed is None else int(seed),
                "trial": None if trial is None else int(trial),
                "episode": int(event.index),
                "env": int(event.env_id),
                "steps": int(event.length),
                "success": bool(event.success),
                "outcome": outcome,
                "rows": recording.episode_rows(event),
                "stem": trial_stem(None if seed is None else int(seed), episode=event.index, outcome=outcome),
            }
        )
    return out


def choose_trials(recording: Any, *, seeds: Sequence[int] | None = None, every: bool = False) -> list[dict[str, Any]]:
    """Returns the trials to attribute: the named seeds, or the first one, or all of them.

    Args:
        recording: The read recording.
        seeds: Seeds the caller named; ``None`` for "not asked".
        every: Whether every trial of the recording was asked for.

    Returns:
        The trials, in the order they closed.

    Raises:
        RecordingError: If the recording has no closed episode at all, a named seed is not one of its trials, or no
            trial of it ran in a world whose frames the recording kept — naming the flag that records them.
    """
    trials = trials_of(recording)
    if not trials:
        raise RecordingError(
            f"{recording.path} holds no closed episode, so there is no trial to attribute; a recording of a run that was "
            f"cut off mid-episode has rows and no episodes (docs/11-recording §5)"
        )
    kept = [trial for trial in trials if recording.frame_axis(trial["env"]) is not None]
    if not kept:
        raise RecordingError(
            f"none of {recording.path}'s {len(trials)} episode(s) ran in a world it kept frames for: the run kept "
            f"{recording.env_index}..{recording.env_index + recording.frame_envs - 1} and its episodes ran in "
            f"{sorted({trial['env'] for trial in trials})}. Record with `--video-env all` to keep every world's frames, "
            f"which is what gives every trial a picture (docs/11-recording §4)"
        )
    if every:
        return kept
    if not seeds:
        return kept[:1]
    known = {trial["seed"]: trial for trial in kept}
    missing = [int(seed) for seed in seeds if int(seed) not in known]
    if missing:
        available = sorted(seed for seed in known if seed is not None)
        listed = available[:8]
        raise RecordingError(
            f"no trial of {recording.path} is seeded {missing}; the seeds it holds are {listed}"
            f"{'...' if len(available) > len(listed) else ''} ({len(available)} of them), and a seed is chosen because a "
            f"trial *is* its seed (runtime.trials)"
        )
    return [known[int(seed)] for seed in seeds]


def _cursor(recording: Any, trial: Mapping[str, Any], row: int) -> int | None:
    """Returns the plan cursor the recording holds for this row, or ``None`` when it does not hold one.

    A cursor of zero means the row's action came from a chunk the model was asked for *at this row*, which is what makes
    the weight an account of a frame the model actually read. Anything else means the row was stepped from a chunk
    computed earlier, and the weight is a counterfactual. Only the environment whose frames a run kept has a cursor
    (`SCOPE_RECORDED`), so a trial in another world gets ``None`` rather than another world's cursor.
    """
    if int(trial["env"]) != int(recording.env_index) or CURSOR_CHANNEL not in recording.channels:
        return None
    return int(round(float(recording.channels[CURSOR_CHANNEL][row, 0, 0])))


def _chosen_rows(
    recording: Any,
    trial: Mapping[str, Any],
    *,
    steps: int,
    control_steps: Sequence[int] | None,
    replan: bool,
) -> list[int]:
    """Returns which rows of one trial to attribute.

    Args:
        recording: The read recording.
        trial: One entry of :func:`trials_of`.
        steps: How many rows to spread evenly through the trial.
        control_steps: Exact control steps, which overrides the other two.
        replan: Whether to take the rows the model was actually asked at.

    Returns:
        Row indices, ascending.

    Raises:
        RecordingError: If a named control step is not in this trial, or no row of it is a replan row.
        ValueError: If ``steps`` is not positive.
    """
    span = trial["rows"]
    rows = list(range(int(span.start), int(span.stop)))
    if control_steps:
        chosen = []
        for step in control_steps:
            row = recording.row_of(int(step))
            if row not in rows:
                raise RecordingError(
                    f"control step {int(step)} is not in the trial seeded {trial['seed']}, which ran control steps "
                    f"{int(recording.steps[rows[0]])}..{int(recording.steps[rows[-1]])}; a step is attributed as part of "
                    f"the trial it belongs to"
                )
            chosen.append(row)
        return sorted(set(chosen))
    if replan:
        found = [row for row in rows if _cursor(recording, trial, row) == 0]
        if not found:
            raise RecordingError(
                f"no row of the trial seeded {trial['seed']} is one the model was asked at: this recording holds no plan "
                f"cursor for it, which is either a run that did not ask for the plan diagnostic (`--diagnostics plan`) or "
                f"a trial in a world the run kept no plan of; drop --replan, or attribute rows spread evenly instead"
            )
        return found[: max(1, int(steps))]
    if int(steps) < 1:
        raise ValueError(f"a trial is attributed at one row at least; got --steps {steps}")
    # Evenly spaced *between* the ends rather than including them: the first row of an episode is the reset it starts
    # from, and `steps` rows that stop half a step short of the last one are the episode rather than its edges.
    return [rows[min(len(rows) - 1, int((index + 0.5) / int(steps) * len(rows)))] for index in range(int(steps))]
