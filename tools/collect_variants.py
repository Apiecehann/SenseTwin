"""Run a study's whole pipeline from one file: collect once, draw every variant, export every dataset.

The two-step collect exists because a physical control step is expensive and a *drawing* is not: **86.8 ms** against
**2.18 ms** (`tests/integration/test_pose_replay.py`). A study that wants N looks of one collection therefore collects
**once** — poses, joints, actions and outcomes, with no sensor built at all — and then draws those poses N times, once
per variant of appearance and camera. This tool is that chain, read from one file (:mod:`runtime.pipeline`)::

    python tools/collect_variants.py --config examples/collect-variants/collect-variants.yml

    1. collect  ->  tools/run_task.py      --no-camera            one state-only run
    2. draw     ->  tools/replay_render.py --appearance-seed S   one complete recording per variant
    3. export   ->  tools/convert_run.py   --export-config F      one dataset per variant

**The driver orchestrates and computes nothing.** Each step is the tool that owns it, and every step is the command a
person would type; the driver decides the *order* and the arguments each one is given, and writes nothing but a
variant's task config — the one file a moved camera needs — and the index at the end. So a step that fails is that
tool's failure, reported with its own message, and every step can be run by hand with the same arguments — which is what
``--plan`` prints.

**A variant is one run directory and one dataset.** The variants of one pipeline share the collection's trajectories by
construction: a replay re-draws the recorded poses and steps no physics, so two variants differ in their *look* and in
nothing else. That is the comparison this whole arrangement exists to make, and it is why the collection's ``seed`` (the
physics draw) and a variant's ``seed`` (the appearance draw) are separate fields.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from deps.settings import ConfigFileError  # noqa: E402
from runtime.pipeline import CollectVariantsFile, VariantCfg, read_variants_config  # noqa: E402
from tasks.config_file import read_task_config  # noqa: E402

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_STEP_FAILED = 3

RUN_TASK = "tools/run_task.py"
REPLAY_RENDER = "tools/replay_render.py"
CONVERT_RUN = "tools/convert_run.py"

COLLECT_TAG = "variants-collect"
"""What the state-only collection's run directory is tagged with [-].

A fixed name rather than a variant's: the collection is *one* run, and a reader looking for the trajectories every
variant was drawn from has to find it without knowing which variant was drawn first.
"""

COLLECTED = "<collected>"
"""Stands in for the collection's directory before anything has run [-].

A run directory carries the timestamp of the moment it was made, so the path a replay is handed does not exist until
the collection has finished. The plan is written with this marker and resolved once there is something to resolve it to,
which is what lets the whole chain be printed before it is run.
"""

MOVED = "<moved>"
"""Stands in for the task config a variant's moved cameras are generated into [-].

A camera's placement is a *param* of the sensor the task config defines (`docs/04-hardware` §13), so a variant that moves
one writes a task config of its own — a copy of the pipeline's own task sheet with that camera's `eye` set — and the
plan prints this marker instead of a path that does not exist yet. A variant that moves no camera is handed the task
sheet itself and no file is written.
"""

DRAWN = "<drawn>"
"""Stands in for the run directory a variant's own drawing writes [-]: what the export step converts.

Each variant keeps its **own** recording — the same rows under a different look — and it is that recording a dataset is
built from, so an export step is about a path that exists only once its draw has run. Exports are sequential in the
plan (draw, export, draw, export) rather than grouped at the end, which is what makes the marker resolvable at the
moment the step is reached and keeps a failed variant from costing the next one its export.
"""


@dataclass(frozen=True, slots=True)
class Step:
    """One command in the chain: what it is called, the tool it runs, and its arguments.

    Attributes:
        name: What the step is in the pipeline — ``collect``, ``draw <tag>``, ``export <tag>`` — for the log and for a
            reader of the printed plan.
        argv: The tool and its arguments, as ``subprocess`` is given them, with the interpreter in front. A tuple and
            never a string, so a path with a space in it stays one argument.
        variant: The variant this step is about [-], or ``None`` for the collection itself.
    """

    name: str
    argv: tuple[str, ...]
    variant: VariantCfg | None = None


def task_file(file: CollectVariantsFile, variant: VariantCfg, into: Path) -> Path | None:
    """Writes the task config one variant's moved cameras are drawn from, and returns its path.

    A variant's ``camera`` is an *overlay* on the base task config: a view the variant names is placed where it says and
    every other field of that camera's entry — its bind, its lens, its resolution, the point it is aimed at and its roll
    — is the task's own. A camera is an entry of the task config's ``sensors:`` block, stating its whole mount
    (`docs/02-tasks` §13), and the sensor file states *roles*, which have nowhere to say where a camera stands — so the
    file this writes is a task config. It is a copy of the pipeline's own task sheet rather than a fragment, because a
    task config is read as a whole: the tool that draws a variant is handed one file, and it is this one.

    **A variant can only move a camera the sheet declares**, because an entry states its whole mount and a fragment
    stating an eye alone is a camera with no frame, no aim and no lens. A move for a view the base does not carry is
    therefore refused by name, with the cameras the sheet does define.

    Args:
        file: The read pipeline file, whose ``task`` is the base sheet.
        variant: The variant to overlay.
        into: The directory to write into.

    Returns:
        The task config to pass to the replay, or ``None`` when the variant moves no camera.

    Raises:
        ValueError: If the variant moves a camera the base task config does not declare.
    """
    if not variant.camera:
        return None
    base: dict = yaml.safe_load(file.resolve(file.block.task).read_text(encoding="utf-8")) or {}
    sensors = {name: value for name, value in (base.get("sensors") or {}).items()}
    # A list of entries, each naming its own sensor — what a task sheet states, and the shape the list has to keep,
    # because a file that states it states all of it: the base's own entries are copied through and the one a variant
    # moves is edited in place.
    entries = [dict(entry or {}) for entry in (sensors.get("entries") or [])]
    of_name = {str(entry.get("name")): entry for entry in entries}
    for view, eye in variant.moved().items():
        # Only the eye: the aim point and the roll are the task's own, so a variant changes where a camera stands and
        # not what it is pointed at (`docs/04-hardware` §13).
        entry = of_name.get(view)
        if entry is None:
            declared = sorted(str(found.get("name")) for found in entries if str(found.get("kind")) == "camera")
            raise ValueError(
                f"variant {variant.tag()!r} moves {view!r}, which {file.block.task} does not declare; this sheet's "
                f"cameras are {declared or 'none'}. A camera is one entry of the task's `sensors:` block and an entry "
                f"states its whole mount, so a variant moves a camera the sheet defines rather than adding a fragment "
                f"of one"
            )
        entry["eye"] = [float(value) for value in eye]
    sensors["entries"] = entries
    block = dict(base)
    block["sensors"] = sensors
    path = into / f"task-{_slug(variant.tag())}.yml"
    path.write_text(yaml.safe_dump(block, sort_keys=False), encoding="utf-8")
    return path


def plan(file: CollectVariantsFile, *, out: Path) -> list[Step]:
    """Returns the commands a pipeline is, in the order they run, with the collection's own path still a marker.

    The whole chain is decided here, before anything is built, so ``--plan`` prints exactly what a run would do and a
    test can check the arguments without a GPU. Every path is absolute by the time it is here: a tool resolves its own
    inputs against the working directory, and this is the one place that knows where the pipeline file's relatives
    point.

    Args:
        file: The read pipeline file.
        out: The directory the runs are created under.

    Returns:
        The steps, the collection first and then one draw and one export per variant.
    """
    block = file.block
    task = file.resolve(block.task)
    sensor = file.resolve(block.sensor)
    export = file.resolve(block.export)
    collect = [
        sys.executable,
        RUN_TASK,
        "--task-config",
        str(task),
        "--mode",
        "collect",
        "--controller",
        "scripted",
        "--episodes",
        str(block.episodes),
        "--num-envs",
        str(block.num_envs),
        "--max-steps",
        str(block.max_steps),
        "--seed",
        str(block.seed),
        "--physics-preset",
        block.physics_preset,
        "--run-root",
        str(out),
        "--tag",
        COLLECT_TAG,
        # The first step of the two: no camera is built at all — `--no-camera` drops the camera kind from the sensor
        # block, leaving the sensors that are not cameras — and the run records the views it *would* have carried so a
        # later drawing knows what to rebuild (`docs/02-tasks` §12).
        "--no-camera",
        "--no-video",
        "--print-every",
        "0",
        "--view",
        "none",
    ]
    if sensor is not None:
        collect += ["--sensor-config", str(sensor)]
    steps = [Step(name="collect", argv=tuple(collect))]
    for variant in block.variants:
        draw = [
            sys.executable,
            REPLAY_RENDER,
            "--recording",
            COLLECTED,
            "--task-config",
            # The task sheet, unless this variant moves a camera: a camera's placement is a param of the sensor the task
            # defines, so a moved one is a generated task config and not a setting on the command line.
            MOVED if variant.camera else str(task),
            "--out",
            str(out),
            "--physics-preset",
            block.physics_preset,
            "--seed",
            str(block.seed),
            "--tag",
            variant.tag(),
            # Every world's frames, and it is not a preference: a dataset carries one video per *episode*, and a
            # collection's episodes are spread across its environments, so a replay that kept one world's frames would
            # produce a recording most of whose episodes have no picture — which the export refuses by name. What this
            # costs is the encode of `num_envs` frames per step, and what it buys is that every variant is a dataset.
            "--video-env",
            "all",
        ]
        if variant.seed is not None:
            draw += ["--appearance-seed", str(variant.seed)]
        if sensor is not None:
            # The roles the collection declared, which is what the drawing pass rebuilds: the views a run observed and
            # the ones it only recorded are the sensor file's statement, and a scene built with another set is refused
            # rather than drawn (`docs/11-recording` §13).
            draw += ["--sensor-config", str(sensor)]
        steps.append(Step(name=f"draw {variant.tag()}", argv=tuple(draw), variant=variant))
        if export is not None:
            steps.append(
                Step(
                    name=f"export {variant.tag()}",
                    argv=(
                        sys.executable,
                        CONVERT_RUN,
                        # The variant's own drawing, not the collection: the numbers are the collection's rows and the
                        # pictures are this variant's, which is the whole point of drawing a collection again.
                        DRAWN,
                        "--export-config",
                        str(export),
                        "--no-successful-only",
                    ),
                    variant=variant,
                )
            )
    return steps


def _slug(tag: str) -> str:
    """Returns a tag as a file name: everything a path cannot hold replaced by a dash [-].

    A variant's tag is a name a person chose, and a name is not a path — a slash in one would put the file somewhere
    nobody looked for it.
    """
    keep = [character if character.isalnum() or character in "-_." else "-" for character in str(tag)]
    return "".join(keep) or "variant"


def _runner(command: Sequence[str]) -> int:
    """Runs one step, with its output going to this process's own streams.

    Inherited streams rather than captured ones: a collection takes minutes and prints its progress, and a captured
    buffer that is only shown when the step ends is a tool that looks hung. It is also what this sandbox allows — a
    subprocess whose output is captured through a pipe is one this environment refuses.
    """
    return subprocess.run(list(command), check=False).returncode


def _run_dir(out: Path, task_id: str, tag: str) -> Path | None:
    """Returns the newest run directory tagged ``tag`` under ``out/<task_id>/``, or ``None`` if there is none.

    A run directory is named ``<timestamp>_<tag>`` (`logger.run.RunDir`), so the tag is what identifies the run a step
    made and the timestamp is what orders two of them. The newest is the one just written, which is the one a later step
    is about: a tag is unique per pipeline (``CollectVariantsCfg`` refuses two variants with one tag), so there is never
    a question of which it is.
    """
    found = sorted(
        (path for path in (out / task_id).glob(f"*_{tag}") if path.is_dir()),
        key=lambda path: path.name,
    )
    return found[-1] if found else None


def main(argv: Sequence[str] | None = None, *, run: Callable[[Sequence[str]], int] = _runner) -> int:
    """Runs the pipeline a file describes.

    Args:
        argv: Command line arguments, or ``None`` for ``sys.argv[1:]``.
        run: How to run one step. Injected so that a test can read the plan without building a scene; every step is
            otherwise a subprocess of the tool that owns it.

    Returns:
        ``0`` when every step succeeded, ``2`` when the file or an argument is refused, ``3`` when a step failed.
    """
    parser = argparse.ArgumentParser(prog="collect_variants.py", description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="the pipeline file: what to collect, which variants, how to export")
    parser.add_argument("--out", default=None, help="directory the runs are created under (default: the file's own `out`)")
    parser.add_argument(
        "--only",
        default=None,
        action="append",
        metavar="TAG",
        help="draw only the variants with this tag; repeat for more than one (default: every variant)",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print the commands the pipeline is, and exit without running any of them",
    )
    parser.add_argument(
        "--keep-going",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="carry on after a step fails and report the failures at the end (default: stop at the first, because a "
        "variant that cannot be drawn is usually one every later variant would fail on too)",
    )
    args = parser.parse_args(argv)

    try:
        file = read_variants_config(args.config)
    except ConfigFileError as exc:
        print(f"[variants] {exc}", file=sys.stderr)
        return EXIT_USAGE

    carried = [variant.tag() for variant in file.block.variants]
    unknown = sorted(set(args.only or ()) - set(carried))
    if unknown:
        print(
            f"[variants] --only names {unknown}, which this pipeline does not carry; it carries {carried}",
            file=sys.stderr,
        )
        return EXIT_USAGE
    out = Path(args.out).resolve() if args.out else Path(file.block.out).resolve()
    task = file.resolve(file.block.task)
    try:
        task_id = read_task_config(task).task_id
    except ConfigFileError as exc:
        print(f"[variants] {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.plan:
        for step in plan(file, out=out):
            print(f"[variants] {step.name}: {' '.join(step.argv)}")
        return EXIT_OK

    wanted = [variant for variant in file.block.variants if args.only is None or variant.tag() in set(args.only)]
    steps = [step for step in plan(file, out=out) if step.variant is None or step.variant.tag() in {v.tag() for v in wanted}]
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="osl-variants-"))
    index: dict = {
        "pipeline": str(file.path),
        "collection": {"tag": COLLECT_TAG, "path": None},
        "variants": [],
    }
    failures: list[str] = []
    collection: Path | None = None
    drawn: Path | None = None
    try:
        for step in steps:
            needed = [name for name, marker in (("collection", COLLECTED), ("draw", DRAWN)) if marker in step.argv]
            missing = {
                "collection": collection,
                "draw": drawn,
            }
            if any(missing[name] is None for name in needed):
                print(
                    f"[variants] {step.name}: {', '.join(needed)} has no run directory yet, so this step has nothing "
                    f"to work from",
                    file=sys.stderr,
                )
                failures.append(step.name)
                break
            argv = list(step.argv)
            for marker, path in ((COLLECTED, collection), (DRAWN, drawn)):
                argv = [str(path) if value == marker else value for value in argv]
            if step.variant is not None and MOVED in argv:
                try:
                    moved = task_file(file, step.variant, scratch)
                except ValueError as exc:
                    # The move has nowhere to land: the base sheet declares no such camera, and an entry states its
                    # whole mount, so there is no fragment to write. A usage error rather than a failed step, and the
                    # same treatment either way — the variant is reported and the pipeline stops or carries on.
                    print(f"[variants] {exc}", file=sys.stderr)
                    failures.append(step.name)
                    if not args.keep_going:
                        break
                    continue
                if moved is not None:
                    argv[argv.index("--task-config") + 1] = str(moved)
            print(f"[variants] {step.name}: {' '.join(argv)}", flush=True)
            code = run(argv)
            if code != EXIT_OK:
                failures.append(step.name)
                print(f"[variants] {step.name} exited {code}", file=sys.stderr)
                if not args.keep_going:
                    break
                continue
            if step.name == "collect":
                collection = _run_dir(out, task_id, COLLECT_TAG)
                index["collection"]["path"] = str(collection) if collection else None
            elif step.variant is not None and step.name.startswith("draw"):
                drawn = _run_dir(out, task_id, step.variant.tag())
                index["variants"].append(
                    {
                        "tag": step.variant.tag(),
                        "seed": step.variant.seed,
                        "camera": {view: list(eye) for view, eye in step.variant.moved().items()},
                        "run": str(drawn) if drawn else None,
                        "dataset": str(drawn / "datasets") if drawn else None,
                    }
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    (out / "variants.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"[variants] index -> {out / 'variants.json'}")
    if failures:
        print(f"[variants] {len(failures)} step(s) failed: {failures}", file=sys.stderr)
        return EXIT_STEP_FAILED
    drawn = len(index["variants"])
    returned = "" if file.block.export else "; the file states no export, so no dataset was written"
    print(f"[variants] {drawn} variant(s) drawn from one collection{returned}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
