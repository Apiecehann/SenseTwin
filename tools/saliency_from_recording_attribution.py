"""Which trials of a recording get a picture, and the index and the page that read them back.

This is the stage the tool calls for a recording: it loads the checkpoint the recording itself names, resolves the
cameras and the answer target, walks the chosen rows, writes one figure per camera, and returns the index that names
every file with its numbers -- successes first -- and the page that shows them.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from policy.attribution import METHOD_ATTENTION, METHOD_GRADIENT, Target, pixel_weight
from policy.checkpoint import load_policy
from recording import RecordingError, read_recording, recording_path
from tools.saliency_from_recording_frames import (
    _plan_error,
    frames_row,
    observation_row,
    resolve_actions,
)
from tools.saliency_from_recording_pictures import (
    _weight_numbers,
    darken,
    figure,
    scale_weight,
)
from tools.saliency_from_recording_trials import (
    _chosen_rows,
    _cursor,
    checkpoint_of,
    choose_trials,
)


SALIENCY_SUBDIR = "saliency"
"""Directory a run's weight pictures are written into, beside its other artefacts [-].

A directory rather than loose PNGs next to ``run.json`` for the reason the videos have one: a set of pictures is one
artefact with several parts, and the index names them.
"""

INDEX_FILE = "saliency.json"
"""The same list as data, beside the page: one object per frame, so a script can read what a person looks at."""

PAGE_FILE = "saliency.html"
"""The page that shows every frame, written beside them."""


def analyse(
    source: str | Path,
    *,
    out: str | Path | None = None,
    seeds: Sequence[int] | None = None,
    every_trial: bool = False,
    steps: int = 1,
    control_steps: Sequence[int] | None = None,
    replan: bool = False,
    views: Sequence[str] | None = None,
    method: str = METHOD_GRADIENT,
    chunk_steps: Sequence[int] | None = None,
    actions: Sequence[Any] | None = None,
    score: str = "l1",
    baseline: str = "grey",
    ig_steps: int = 16,
    patch: int = 30,
    stride: int = 30,
    occlusion_batch: int = 8,
    sign: str = "abs",
    reduce: str = "max",
    normalise: str = "percentile",
    percentile: float = 99.0,
    gamma: float = 1.0,
    floor: float = 0.0,
    device: str | None = None,
    page: bool = True,
) -> dict[str, Any]:
    """Writes the weight pictures of a recording's trials, and returns the index of what was written.

    Args:
        source: The ``.rrd`` to read, or the run directory holding it.
        out: Directory to write the pictures into; ``None`` for ``<run>/saliency``.
        seeds: Seeds to attribute; ``None`` for the recording's first trial unless ``every_trial``.
        every_trial: Attribute every trial the recording kept frames for.
        steps: How many rows to attribute per trial, spread evenly through it.
        control_steps: Exact control steps to attribute, which overrides ``steps`` and ``replan``.
        replan: Attribute the rows the model actually re-read (its plan cursor is zero), where the recording says.
        views: Cameras to attribute; ``None`` for the ones the checkpoint reads.
        method: One of ``policy.attribution.METHODS``.
        chunk_steps: Rows of the answer chunk to explain; ``None`` for all of them.
        actions: Action channels to explain, by name or index; ``None`` for all of them.
        score: One of ``policy.attribution.SCORES``.
        baseline: One of ``policy.attribution.BASELINES``; the methods that need a reference frame use it.
        ig_steps: How finely the integrated-gradients path is sampled.
        patch: Side of one occluded block [px].
        stride: Distance between two occluded blocks [px].
        occlusion_batch: How many occluded variants are handed to the model at once.
        sign: One of ``policy.attribution.SIGNS``.
        reduce: One of ``policy.attribution.CHANNEL_REDUCTIONS``.
        normalise: How the weight becomes a multiplier in ``[0, 1]``.
        percentile: The percentile that sets the scale under ``normalise="percentile"``.
        gamma: Exponent applied to the weight before it multiplies the frame.
        floor: What the least-weighted pixel is multiplied by.
        device: Where to run the model; ``None`` for a GPU when there is one.
        page: Whether to write the HTML page beside the index.

    Returns:
        The index: the settings, then one entry per written picture with its numbers.

    Raises:
        RecordingError: If the path is not a recording, it holds no trial whose frames were kept, its checkpoint is not
            there, a channel the model reads is missing from it, or an action name is not one the checkpoint answers.
        CheckpointMismatch: If the checkpoint is not for the task the recording recorded.
        ValueError: If a flag's value is not one this tool knows.
    """
    path = recording_path(Path(source))
    recording = read_recording(path)
    # Which trials to attribute is asked before the checkpoint is loaded: it is answered by the recording alone, and a
    # seed that is not one of its trials should not cost a 127 MB read and a model build first.
    trials = choose_trials(recording, seeds=seeds, every=every_trial)
    checkpoint = checkpoint_of(recording)
    where = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_policy(
        checkpoint,
        device=where,
        # The recording states the task's own spec hash, which is the whole reason a checkpoint's identity carries one:
        # the observation terms, the success predicate and the MDP are all in that hash, so a checkpoint recorded against
        # another one is a model for a different task and its weights are of another task's pixels.
        spec_hash=recording.identity.get("spec_hash") or None,
        cameras=recording.views or None,
    )
    chosen_views = tuple(str(name) for name in (views if views is not None else model.cameras))
    missing = [name for name in chosen_views if name not in recording.views]
    if missing:
        raise RecordingError(
            f"the model reads the camera(s) {missing} and this recording holds frames of {list(recording.views)}; a "
            f"camera is selected by name, so a view the run did not keep has no frames to attribute"
        )
    if not chosen_views:
        raise RecordingError(
            f"the checkpoint {checkpoint} reads no camera, so it has no pixels to attribute; a state-only model is "
            f"explained by its proprioception and not by a picture (policy.attribution explains an answer over frames)"
        )
    target = Target(
        steps=None if chunk_steps is None else tuple(int(value) for value in chunk_steps),
        actions=None if actions is None else resolve_actions(actions, model),
        score=score,
    )
    out = Path(out) if out is not None else path.parent / SALIENCY_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for trial in trials:
        axis = recording.frame_axis(trial["env"])
        for row in _chosen_rows(recording, trial, steps=steps, control_steps=control_steps, replan=replan):
            entries.extend(
                _attribute_row(
                    recording, model, trial, row, int(axis), chosen_views, out, where,
                    method=method, target=target, baseline=baseline, ig_steps=ig_steps, patch=patch, stride=stride,
                    occlusion_batch=occlusion_batch, sign=sign, reduce=reduce, normalise=normalise,
                    percentile=percentile, gamma=gamma, floor=floor,
                )
            )
    index = _index(
        recording, checkpoint, entries,
        method=method, target=target, baseline=baseline, ig_steps=ig_steps, patch=patch, stride=stride,
        sign=sign, reduce=reduce, normalise=normalise, percentile=percentile, gamma=gamma, floor=floor,
        views=chosen_views,
    )
    (out / INDEX_FILE).write_text(json.dumps(index, indent=2), encoding="utf-8")
    if page:
        (out / PAGE_FILE).write_text(_page(index), encoding="utf-8")
    return index


def _attribute_row(
    recording: Any,
    model: Any,
    trial: Mapping[str, Any],
    row: int,
    axis: int,
    views: Sequence[str],
    out: Path,
    device: Any,
    **settings: Any,
) -> list[dict[str, Any]]:
    """Writes one row's picture per camera and returns their entries.

    The model is asked once for the row's plan error and once more by each method, because the two are different
    questions: the first is "is this the model that ran", and it is answered against the recording's own plan.
    """
    observation = observation_row(recording, model, row=row, env=axis)
    frames, pixels = frames_row(recording, views, row=row, env=axis, device=device)
    weight = pixel_weight(
        model,
        observation,
        frames,
        method=settings["method"],
        target=settings["target"],
        baseline=settings["baseline"],
        ig_steps=settings["ig_steps"],
        patch=settings["patch"],
        stride=settings["stride"],
        chunk=settings["occlusion_batch"],
        sign=settings["sign"],
        reduce=settings["reduce"],
    )
    values = weight.detach().to("cpu").numpy()
    step = int(recording.steps[row])
    cursor = _cursor(recording, trial, row)
    error = _plan_error(model, observation, frames, recording, row, cursor)
    entries: list[dict[str, Any]] = []
    for index, view in enumerate(views):
        scaled = scale_weight(values[0, index], normalise=settings["normalise"], percentile=settings["percentile"])
        name = f"{trial['stem']}-{view}-step{step:04d}.png"
        figure(pixels[index], scaled, view=view, floor=settings["floor"], gamma=settings["gamma"]).save(out / name)
        entries.append(
            {
                "stem": trial["stem"],
                "seed": trial["seed"],
                "trial": trial["trial"],
                "episode": trial["episode"],
                "env": trial["env"],
                "outcome": trial["outcome"],
                "success": trial["success"],
                "step": step,
                "row": int(row),
                "step_in_trial": int(row - trial["rows"].start),
                "steps_in_trial": int(trial["steps"]),
                "view": view,
                "file": name,
                "weight": _weight_numbers(values[0, index]),
                "cursor": cursor,
                "plan_error": error,
            }
        )
    return entries


def _index(recording: Any, checkpoint: Path, entries: Sequence[Mapping[str, Any]], **settings: Any) -> dict[str, Any]:
    """Returns the index a run's pictures are read with: the settings, then every frame, successes first."""
    order = {"success": 0, "failed": 1, "error": 2}
    ordered = sorted(
        (dict(entry) for entry in entries),
        key=lambda entry: (order.get(str(entry["outcome"]), 3), entry["seed"] or 0, entry["step"], entry["view"]),
    )
    target = settings["target"]
    return {
        "source": str(recording.path),
        "checkpoint": str(checkpoint),
        "run": recording.identity.get("run"),
        "task_id": recording.identity.get("task_id"),
        "plant": recording.identity.get("plant"),
        "method": settings["method"],
        "target": {
            "steps": None if target.steps is None else list(target.steps),
            "actions": None if target.actions is None else list(target.actions),
            "score": target.score,
        },
        "baseline": settings["baseline"],
        "ig_steps": int(settings["ig_steps"]),
        "patch": int(settings["patch"]),
        "stride": int(settings["stride"]),
        "sign": settings["sign"],
        "reduce": settings["reduce"],
        "views": list(settings["views"]),
        "display": {
            "normalise": settings["normalise"],
            "percentile": float(settings["percentile"]),
            "gamma": float(settings["gamma"]),
            "floor": float(settings["floor"]),
        },
        "counts": {
            "frames": len(ordered),
            "trials": len({entry["stem"] for entry in ordered}),
            "success": sum(1 for entry in ordered if entry["outcome"] == "success"),
            "failed": sum(1 for entry in ordered if entry["outcome"] == "failed"),
            "error": sum(1 for entry in ordered if entry["outcome"] == "error"),
        },
        "frames": ordered,
    }


def _page(index: Mapping[str, Any]) -> str:
    """Returns the page that shows every picture of a run, with the settings that made them."""
    display = index["display"]
    target = index["target"]
    scores = "all rows, all channels" if target["steps"] is None and target["actions"] is None else str(target)
    blocks = []
    for entry in index["frames"]:
        cursor = entry["cursor"]
        where = (
            "the model was asked here"
            if cursor == 0
            else ("the model was not asked at this row" if cursor is None else f"{cursor} row(s) into an open chunk")
        )
        error = entry["plan_error"]
        measured = "" if error is None else f" · its chunk is {error:.4f} from the one recorded beside it"
        # An attention map is a share *per feature cell*, so how peaked it is is the number that says whether the plan
        # read a place or spread itself out; how much of the attention each camera took is the model's own split, which a
        # run records as the `attention` diagnostic (docs/11-recording §8) and which the map on a picture cannot state.
        weight = entry["weight"]
        peaked = (
            f" · peaked ×{weight['max'] / weight['mean']:.2f} over its cells (1 is even)"
            if index["method"] == METHOD_ATTENTION and weight["mean"] > 0.0
            else ""
        )
        blocks.append(
            f'  <figure id="{html.escape(Path(entry["file"]).stem)}">\n'
            f'    <img src="{html.escape(entry["file"])}" alt="{html.escape(entry["file"])}">\n'
            f'    <figcaption>seed {entry["seed"]} — {entry["outcome"]}, control step {entry["step"]} '
            f'({entry["step_in_trial"]} of {entry["steps_in_trial"]}), environment {entry["env"]}, '
            f'{html.escape(str(entry["view"]))}: {where}{measured}{peaked}<br>weight max {weight["max"]:.3e}, '
            f'mean {weight["mean"]:.3e}, p99 {weight["p99"]:.3e}, '
            f'{weight["ignored_fraction"] * 100:.1f}% of pixels below a quarter of the peak</figcaption>\n'
            f"  </figure>"
        )
    counts = index["counts"]
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            f"<title>what the model looked at — {html.escape(str(index['run']))}</title>",
            "<style>",
            "  body { font-family: system-ui, sans-serif; margin: 1.5rem; background: #111; color: #eee; }",
            "  h1 { font-size: 1.2rem; }",
            "  figure { margin: 0 0 1.5rem; }",
            "  img { max-width: 72rem; width: 100%; background: #000; display: block; }",
            "  figcaption, .note { color: #aaa; font-size: .85rem; margin-top: .25rem; }",
            "  code { color: #cfc; }",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>what the model looked at — {html.escape(str(index['run']))}</h1>",
            f'<p class="note">{counts["frames"]} frame(s) of {counts["trials"]} trial(s): {counts["success"]} success, '
            f'{counts["failed"]} failed, {counts["error"]} error. Method <code>{html.escape(str(index["method"]))}</code> '
            f'of {html.escape(scores)}, baseline <code>{html.escape(str(index["baseline"]))}</code>, sign '
            f'<code>{html.escape(str(index["sign"]))}</code>, the strongest channel per pixel. Drawn by '
            f'<code>{html.escape(str(display["normalise"]))}</code> at {display["percentile"]:.0f} with floor '
            f'{display["floor"]:.2f} and gamma {display["gamma"]:.2f}.<br>Left to right: the frame the model read, the '
            f'weight it gave each pixel, and the frame with that weight multiplied in — ignored pixels go dark. The '
            f'checkpoint is {html.escape(str(index["checkpoint"]))} ({html.escape(str(index["plant"]))} arm) and the '
            f'recording is {html.escape(str(index["source"]))}.</p>',
            *blocks,
            "</body>",
            "</html>",
            "",
        ]
    )
