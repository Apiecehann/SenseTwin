"""A model's weight on each pixel of its own input, drawn on the frame it read.

Since Module 11 a run writes one ``.rrd`` and that file *is* the run (`docs/11-recording`): the states, the actions, the
task's observation, and — for a run that kept them — every camera's frames at every control step of every environment. An
evaluation of a model therefore already holds everything needed to ask **what that model was looking at**, and the one
other thing needed is the checkpoint it ran, whose path the recording's own identity carries (a checkpoint is named at run
time and the name is recorded; nothing here guesses it). So this tool reads a trial's rows out of the recording, rebuilds
the exact observation the model was handed — the proprioception by **channel name**, out of the recorded observation
columns, and the frames out of the recorded camera entities — runs the model on those frames, and writes the weight
`policy.attribution` computes back onto the picture.

**The picture.** For each chosen frame and each camera the model reads, one PNG with three panels side by side:

* the frame as it was recorded;
* the weight as a grey image, white where the pixel mattered most;
* the frame **multiplied by the weight scaled to ``[0, 1]``**, which is the question the tool exists to answer — the
  pixels the model ignored go dark, and what is left is what the answer rests on.

Scaling is a display decision and is therefore a flag (``--normalise``): the weight itself is in the units of the score's
change per pixel, which is not a picture. ``max`` scales by the strongest pixel, ``mean`` by the average one (the least
dark and the most readable, and the right choice when the interesting thing is *relative* weight), and ``percentile`` —
the default — by the 99th, which survives the single hot pixel that ``max`` would let set the scale for the whole frame.
``--floor`` lifts the darkest pixels off black and ``--gamma`` bends the curve between them.

**What the weight means is a choice, and the tool makes you make it.** ``--method`` is `policy.attribution`'s, and the
default there is the gradient for the reason it gives: it needs no baseline chosen for it. Read that module for what each
one is a claim about — the five are not five estimators of one number. A method that computes its weight coarsely
(``occlusion`` per block, ``attention`` per feature cell) draws a blocky picture, and that blockiness is the method's own
resolution rather than an artefact here.

**Two honest caveats, and one of them is measured.**

* *The recording's frames are JPEG.* The model read the renderer's bytes and the recording stored them encoded, so the
  weight is of the pixels as they came *out* of the codec. The difference is not argued about here: where a run recorded
  the model's own plan (``--diagnostics plan``, `docs/11-recording` §8) this tool re-predicts the chunk from the
  recording's frames and prints how far that lands from the chunk the run recorded — the re-encode's effect on the
  model's answer, in the model's own action units.
* *A row is not always a row the model decided at.* A chunk is open loop over its length, so the model is asked once every
  ``chunk_size`` control steps and the rows between them were stepped from a chunk computed earlier. Where the recording
  carries the plan cursor this tool reports it per frame, and ``--replan`` chooses the rows the model actually re-read
  instead of rows spread evenly through the trial. A weight at a row the model never saw is the counterfactual "what it
  would have answered if asked here", which is a different sentence.

Usage:
    python tools/saliency_from_recording.py runs/<task>/<run>
    python tools/saliency_from_recording.py <run>/recording.rrd --trial 21 --steps 4
    python tools/saliency_from_recording.py <run> --all-trials --method occlusion --patch 30
    python tools/saliency_from_recording.py <run> --trial 120 --method attention --normalise mean

**What lives where.** This file is the tool's face: ``main`` keeps the parser and the stages of a recording in their
order, and the siblings beside it hold the work by subject -- ``tools/saliency_from_recording_trials`` which trials a
recording holds and which rows of them get a picture, ``tools/saliency_from_recording_frames`` the observation and the
frames a model was handed and the answer measured from them, ``tools/saliency_from_recording_pictures`` the scale, the
darkening and the three-panel figure, and ``tools/saliency_from_recording_attribution`` the walk over the trials, the
index and the page. Every name that was importable from here before the split still is: the tool's own imports are
kept, and everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from policy.attribution import (  # noqa: E402
    BASELINES,
    CHANNEL_REDUCTIONS,
    METHODS,
    METHOD_ATTENTION,
    METHOD_GRADIENT,
    SCORES,
    SIGNS,
    Target,
    pixel_weight,
)  # noqa: E402

from policy.checkpoint import CheckpointMismatch, load_policy  # noqa: E402
from policy.encoders import CAMERA_GROUP  # noqa: E402
from recording import (  # noqa: E402
    RECORDING_SUFFIX,
    ROLE_OBSERVATION,
    RecordingError,
    read_recording,
    recording_path,
)
from runtime.diagnostics import PLAN_PREFIX  # noqa: E402
from visualization.gallery import outcome_of, trial_stem  # noqa: E402
from visualization.software import side_by_side  # noqa: E402

from tools.saliency_from_recording_attribution import (  # noqa: E402
    INDEX_FILE,
    PAGE_FILE,
    SALIENCY_SUBDIR,
    _attribute_row,
    _index,
    _page,
    analyse,
)
from tools.saliency_from_recording_frames import (  # noqa: E402
    PLAN_CHANNEL,
    _plan_error,
    frames_row,
    observation_row,
    resolve_actions,
)
from tools.saliency_from_recording_pictures import (  # noqa: E402
    BACKGROUND,
    LABEL_HEIGHT,
    NORMALISATIONS,
    PANEL_PARTS,
    QUARTER,
    _weight_numbers,
    darken,
    figure,
    scale_weight,
)
from tools.saliency_from_recording_trials import (  # noqa: E402
    CURSOR_CHANNEL,
    _chosen_rows,
    _cursor,
    checkpoint_of,
    choose_trials,
    trials_of,
)


def main(argv: list[str] | None = None) -> int:
    """Writes the weight pictures of a recording's trials.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        ``0`` on success, ``3`` for a recording, a checkpoint or a view that cannot be attributed.
    """
    parser = argparse.ArgumentParser(
        description="Draw a model's weight on the pixels of its own input, out of a run's recording (docs/09-policy)."
    )
    parser.add_argument("recording", help=f"a recording{RECORDING_SUFFIX}, or the run directory holding it")
    parser.add_argument(
        "--out", default=None, help=f"directory to write the pictures into (default: <run>/{SALIENCY_SUBDIR})"
    )
    parser.add_argument(
        "--trial", default=None, help="comma-separated seeds of the trials to attribute (default: the first one)"
    )
    parser.add_argument(
        "--all-trials",
        default=False, action=argparse.BooleanOptionalAction,
        help="attribute every trial whose frames the recording kept, not just one",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="how many rows to attribute per trial, spread evenly through it (default: 1)",
    )
    parser.add_argument(
        "--step",
        action="append",
        type=int,
        default=None,
        metavar="N",
        help="an exact control step to attribute; repeatable, and it overrides --steps and --replan",
    )
    parser.add_argument(
        "--replan",
        default=False, action=argparse.BooleanOptionalAction,
        help="attribute the rows the model was actually asked at (its plan cursor is zero) instead of rows spread "
        "evenly through the trial — those are the frames it read when it decided, where the run recorded the plan",
    )
    parser.add_argument("--views", default=None, help="comma-separated cameras (default: the ones the checkpoint reads)")
    parser.add_argument(
        "--method", default=METHOD_GRADIENT, choices=list(METHODS), help="how a pixel's weight is computed"
    )
    parser.add_argument("--score", default="l1", choices=list(SCORES), help="how the answer's numbers become one scalar")
    parser.add_argument(
        "--chunk-steps", default=None, help="comma-separated rows of the answer chunk to explain (default: all of them)"
    )
    parser.add_argument(
        "--actions", default=None, help="comma-separated action channels to explain, by name or index (default: all)"
    )
    parser.add_argument("--sign", default="abs", choices=list(SIGNS), help="which side of the derivative to keep")
    parser.add_argument(
        "--reduce", default="max", choices=list(CHANNEL_REDUCTIONS), help="how a pixel's channels become one number"
    )
    parser.add_argument("--baseline", default="grey", choices=list(BASELINES), help="what 'nothing to see' means")
    parser.add_argument("--ig-steps", type=int, default=16, help="points the integrated-gradients path is sampled at")
    parser.add_argument("--patch", type=int, default=30, help="side of one occluded block [px]")
    parser.add_argument("--stride", type=int, default=30, help="distance between two occluded blocks [px]")
    parser.add_argument("--occlusion-batch", type=int, default=8, help="occluded variants handed to the model at once")
    parser.add_argument(
        "--normalise", default="percentile", choices=list(NORMALISATIONS), help="how the weight is scaled for the view"
    )
    parser.add_argument("--percentile", type=float, default=99.0, help="the percentile that sets the scale (default: 99)")
    parser.add_argument("--gamma", type=float, default=1.0, help="exponent applied to the weight before it darkens a pixel")
    parser.add_argument("--floor", type=float, default=0.0, help="what the least-weighted pixel is multiplied by")
    parser.add_argument("--device", default=None, help="torch device to run the model on (default: cuda when there is one)")
    parser.add_argument(
        "--page",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write the HTML page (the default); --no-page writes the index but not the page",
    )
    args = parser.parse_args(argv)

    try:
        if args.all_trials and args.trial:
            raise ValueError(
                "--trial names the seeds to attribute and --all-trials attributes every trial; the two are different "
                "questions and one command cannot answer both"
            )
        index = analyse(
            args.recording,
            out=args.out,
            seeds=[int(value) for value in args.trial.split(",") if value.strip()] if args.trial else None,
            every_trial=bool(args.all_trials),
            steps=args.steps,
            control_steps=args.step,
            replan=bool(args.replan),
            views=[name for name in args.views.split(",") if name.strip()] if args.views else None,
            method=args.method,
            chunk_steps=None if args.chunk_steps is None else [
                int(value) for value in args.chunk_steps.split(",") if value.strip()
            ],
            actions=None if args.actions is None else [value for value in args.actions.split(",") if value.strip()],
            score=args.score,
            baseline=args.baseline,
            ig_steps=args.ig_steps,
            patch=args.patch,
            stride=args.stride,
            occlusion_batch=args.occlusion_batch,
            sign=args.sign,
            reduce=args.reduce,
            normalise=args.normalise,
            percentile=args.percentile,
            gamma=args.gamma,
            floor=args.floor,
            device=args.device,
            page=args.page,
        )
    except (RecordingError, CheckpointMismatch, ValueError) as exc:
        print(f"[saliency] {exc}", file=sys.stderr)
        return 3

    counts = index["counts"]
    where = Path(args.out) if args.out else Path(index["source"]).parent / SALIENCY_SUBDIR
    print(
        f"[saliency] {counts['frames']} frame(s) of {counts['trials']} trial(s) by {index['method']}: "
        f"{counts['success']} success, {counts['failed']} failed, {counts['error']} error"
    )
    print(f"[saliency] checkpoint {index['checkpoint']} ({index['plant']} arm) on {index['views']}")
    measured = [entry["plan_error"] for entry in index["frames"] if entry["plan_error"] is not None]
    if measured:
        print(
            f"[saliency] re-predicted {len(measured)} row(s) the model was asked at: worst chunk difference "
            f"{max(measured):.4f} from the chunk the run recorded — the recording's JPEG re-encode, in the model's own "
            f"action units"
        )
    idle = [entry for entry in index["frames"] if entry["cursor"] is not None and entry["cursor"] > 0]
    if idle:
        print(
            f"[saliency] WARNING: {len(idle)} frame(s) are rows the model did not re-read (it was partway through an open "
            f"chunk); their weight is what it would answer if asked there. `--replan` picks the rows it did read",
            file=sys.stderr,
        )
    print(f"[saliency] index {where / INDEX_FILE}; page {where / PAGE_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
