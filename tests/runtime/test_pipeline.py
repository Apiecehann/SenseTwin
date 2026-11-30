"""`runtime/pipeline.py` and the driver that reads it: what a study's two-step chain is, as a value.

A pipeline is a *statement* — what to collect, which looks to draw from it, how each is exported — and the tool's only
job is the order. So what is worth testing without a GPU is that the statement is typed (a variant with no eye, two
variants with one tag, a path that resolves against the wrong directory are all refusals rather than a run that goes
halfway) and that the chain it becomes is the commands the three tools actually take: `tools/run_task.py --no-camera`,
`tools/replay_render.py` once per variant, `tools/convert_run.py` once per variant's **own** recording.

The end-to-end run is not here. It builds two scenes and takes minutes, which is what
`examples/collect-variants/run.sh` is for.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from deps.settings import ConfigFileError
from runtime.pipeline import (
    CameraPlacementCfg,
    CollectVariantsCfg,
    VariantCfg,
    read_variants_config,
)
from tasks.config_file import read_task_config
from tools.collect_variants import COLLECT_TAG, COLLECTED, DRAWN, MOVED, main, plan, task_file

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "collect-variants" / "collect-variants.yml"
SHEET = ROOT / "examples" / "configs" / "move-cup.yml"
TASK = "OSL-MoveCup-Franka-Warp-v0"


def _body(*lines: tuple[str, object]) -> str:
    """Returns a pipeline file's text from its top-level fields, in the order they are given."""
    return "".join(f"{key}: {value}\n" for key, value in lines)


def _write(tmp_path: Path, body: str, name: str = "variants.yml") -> Path:
    """Writes a pipeline file and returns its path."""
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_a_variant_is_a_tag_and_a_draw():
    """A variant's tag is its name, or its seed: the seed *is* the variant, and a name that hid it would hide that."""
    assert VariantCfg(seed=7).tag() == "replay-look-7"
    assert VariantCfg().tag() == "replay-recorded-look", "no seed is a variant that draws nothing"
    assert VariantCfg(name="scene-closer", seed=7).tag() == "scene-closer"

    moved = VariantCfg(camera=(CameraPlacementCfg(view="scene", eye=(1.35, -1.15, 1.15)),))
    assert moved.moved() == {"scene": (1.35, -1.15, 1.15)}
    assert VariantCfg().moved() == {}, "a variant that moves nothing states no camera"


def test_the_file_typed_into_the_block_and_the_paths_resolve_against_the_file(tmp_path):
    """Every path is relative to the sheet, so the sheet and the files it points at travel together."""
    nested = tmp_path / "study"
    nested.mkdir()
    path = nested / "variants.yml"
    path.write_text(
        _body(
            ("task", "move-cup.yml"),
            ("sensor", "../sensors.yml"),
            ("export", "export.yml"),
            ("variants", "[{seed: 7}, {name: scene-closer, seed: 8, camera: [{view: scene, eye: [1.0, 2.0, 3.0]}]}]"),
        ),
        encoding="utf-8",
    )
    read = read_variants_config(path)
    assert read.block.task == "move-cup.yml"
    assert read.block.variants[1].tag() == "scene-closer"
    assert read.block.variants[1].camera[0].eye == (1.0, 2.0, 3.0)
    assert read.resolve(read.block.task) == nested / "move-cup.yml"
    assert read.resolve(read.block.sensor) == tmp_path / "sensors.yml", "one level up is one level up"
    assert read.resolve(None) is None
    assert read.stated == ("task", "sensor", "export", "variants")


def test_a_pipeline_that_cannot_be_one_is_refused_where_it_is_read(tmp_path):
    """Six refusals, each a run that would otherwise go halfway: no scene, no looks, or two runs with one tag."""
    cases = (
        (_body(("variants", "[{seed: 7}]")), "needs the task config file"),
        (_body(("task", "'   '"), ("variants", "[{seed: 7}]")), "needs the task config file"),
        (_body(("task", "move-cup.yml"), ("variants", "[]")), "variants is empty"),
        (
            _body(("task", "move-cup.yml"), ("episodes", 0), ("variants", "[{seed: 7}]")),
            "episodes is a positive whole number",
        ),
        (
            _body(("task", "move-cup.yml"), ("variants", "[{seed: 7}, {seed: 7}]")),
            "name the same tag twice",
        ),
        (
            _body(
                ("task", "move-cup.yml"),
                ("variants", "[{camera: [{view: scene, eye: [1.0, 2.0]}]}]"),
            ),
            "an eye is three numbers",
        ),
        (
            _body(("task", "move-cup.yml"), ("variants", "[{camera: [{view: '', eye: [1, 2, 3]}]}]")),
            "names it (view)",
        ),
        (
            _body(
                ("task", "move-cup.yml"),
                (
                    "variants",
                    "[{camera: [{view: scene, eye: [1, 2, 3]}, {view: scene, eye: [4, 5, 6]}]}]",
                ),
            ),
            "places ['scene'] twice",
        ),
    )
    for body, fragment in cases:
        with pytest.raises(ConfigFileError) as excinfo:
            read_variants_config(_write(tmp_path, body))
        assert fragment in str(excinfo.value), (body, str(excinfo.value))


def test_the_chain_is_the_commands_the_three_tools_take(tmp_path):
    """One collection, then a draw and an export per variant — and the export is of the variant's *own* recording.

    The distinction is the whole arrangement: the numbers are the collection's rows, so an export pointed at the
    collection would write every variant's dataset out of a recording that has frames in none of them.
    """
    read = read_variants_config(EXAMPLE)
    steps = plan(read, out=ROOT / "runs")
    names = [step.name for step in steps]
    assert names == [
        "collect",
        "draw replay-look-7",
        "export replay-look-7",
        "draw replay-look-8",
        "export replay-look-8",
    ], "the collection first, then draw/export per variant in the file's own order"

    collect = steps[0].argv
    assert "tools/run_task.py" in collect[1]
    assert ("--mode", "collect") == (collect[collect.index("--mode")], collect[collect.index("--mode") + 1])
    assert "--no-camera" in collect, "the first step is the one that builds no sensor"
    assert "--no-video" in collect
    assert collect[collect.index("--tag") + 1] == COLLECT_TAG
    assert collect[collect.index("--task-config") + 1] == str(ROOT / "examples" / "configs" / "move-cup.yml")
    assert collect[collect.index("--sensor-config") + 1] == str(ROOT / "examples" / "configs" / "sensors.yml")

    draw = steps[1].argv
    assert draw[draw.index("--recording") + 1] == COLLECTED, "the collection's directory is a marker until it exists"
    assert draw[draw.index("--appearance-seed") + 1] == "7"
    assert draw[draw.index("--tag") + 1] == "replay-look-7"
    assert draw[draw.index("--video-env") + 1] == "all", "a dataset needs a picture of every episode"
    assert draw[draw.index("--task-config") + 1] == str(ROOT / "examples" / "configs" / "move-cup.yml"), (
        "a variant that moves no camera is drawn from the pipeline's own task sheet"
    )
    assert draw[draw.index("--sensor-config") + 1] == str(ROOT / "examples" / "configs" / "sensors.yml"), (
        "and the roles are handed on unchanged: they are what a drawing rebuilds"
    )

    export = steps[2].argv
    assert export[2] == DRAWN, "not the collection: each variant's dataset is built from its own drawing"
    assert export[export.index("--export-config") + 1] == str(ROOT / "examples" / "configs" / "export.yml")


def _copy_of_the_sheet(tmp_path: Path, **changed) -> Path:
    """Writes the shipped task sheet into *tmp_path*, with the named entry fields changed, and returns its path.

    A copy rather than a second mount: the shipped sheet is the one home of the measured numbers (`docs/04-hardware`
    §13.1), and what the tests below are about is a *copy* of a task sheet with one camera's entry changed — which is
    what a variant's generated file is. ``changed`` maps an entry name to the fields that entry states differently.
    """
    settings = dict(read_task_config(SHEET).settings)
    sensors = dict(settings["sensors"])
    sensors["entries"] = [
        {**entry, **changed.get(entry["name"], {})} for entry in sensors["entries"]
    ]
    sensors["renderer"] = "newton_warp"
    settings["sensors"] = sensors
    path = tmp_path / "task.yml"
    path.write_text(yaml.safe_dump({"task": TASK, **settings}, sort_keys=False), encoding="utf-8")
    return path


def test_a_variant_that_moves_a_camera_is_drawn_from_a_task_config_of_its_own(tmp_path):
    """A placement is a field of the sensor entry the task sheet states, so the overlay is a task sheet.

    What a variant changes is one field of one entry — the ``eye`` of the entry the view it moves is declared by — and
    everything else comes through, because a task config is read as a whole: the tool that draws a variant is handed one
    file. The entry keeps its aim, its roll, its lens and its resolution, which is the difference between moving a
    camera and re-defining one; the sensor file keeps stating roles, which is why it is handed to the same step
    unchanged.
    """
    base = _copy_of_the_sheet(tmp_path, wrist={"fov_deg": 120})
    path = _write(
        tmp_path,
        _body(
            ("task", str(base)),
            ("sensor", "sensors.yml"),
            (
                "variants",
                "[{name: scene-closer, seed: 7, camera: [{view: scene, eye: [1.35, -1.15, 1.15]}]}, {seed: 8}]",
            ),
        ),
    )
    read = read_variants_config(path)
    moved, still = read.block.variants

    written = task_file(read, moved, tmp_path)
    assert written is not None and written.name == "task-scene-closer.yml"
    block = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert block["task"] == TASK, "the sheet it copies comes through, its task line included"
    assert block["episode"] == {"length_s": 22.0}, "and everything else the sheet states"
    assert block["sensors"]["renderer"] == "newton_warp", "the sensor block's other fields come through too"
    entries = {entry["name"]: entry for entry in block["sensors"]["entries"]}
    assert entries["wrist"]["fov_deg"] == 120, "the task's own entry is copied, and not replaced"
    assert entries["scene"]["eye"] == [1.35, -1.15, 1.15], "and this variant's eye is written into its entry"
    assert entries["scene"]["fov_deg"] == pytest.approx(58.109208), "a variant moves a camera and does not re-lens it"
    built = read_task_config(written).build()
    assert built.sensors.entry("scene").eye == (1.35, -1.15, 1.15), (
        "and it is a task config a run can be built from: the placement lands on the config a replay reads"
    )
    assert built.sensors.entry("wrist").fov_deg == 120, "with the base sheet's own statement beside it"

    # A variant that moves nothing is handed the pipeline's own task sheet: no file is written for it.
    assert task_file(read, still, tmp_path) is None


def test_the_plan_names_every_step_and_runs_nothing(tmp_path, capsys):
    """`--plan` is the whole chain printed, which is what makes every step runnable by hand."""
    assert main(["--config", str(EXAMPLE), "--plan"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 5, printed
    assert printed[0].startswith("[variants] collect:")
    assert "tools/run_task.py" in printed[0]
    assert "tools/replay_render.py" in printed[1]
    assert "tools/convert_run.py" in printed[2]
    assert COLLECTED in printed[1], "the plan says a path that does not exist yet, and says it with a marker"
    assert DRAWN in printed[2]


def test_a_moved_camera_reaches_the_draw_step_as_a_generated_task_config(tmp_path):
    """The marker the plan prints is what `main` turns into a file, and only the draw step is handed one.

    The runner is injected, so this is the plumbing and not a run: each step creates the directory the driver expects it
    to have created, and what is asserted is the argv a study's steps would actually be given. The collection is handed
    the pipeline's own task sheet — it builds no camera at all — and the draw is handed a copy of that sheet with the
    variant's `eye` in it, because a camera is an entry of the task's `sensors:` block and not a role.
    """
    base = _copy_of_the_sheet(tmp_path)
    path = _write(
        tmp_path,
        _body(
            ("task", str(base)),
            ("sensor", "sensors.yml"),
            ("variants", "[{name: scene-closer, seed: 7, camera: [{view: scene, eye: [1.0, 2.0, 3.0]}]}]"),
            ("out", str(tmp_path / "runs")),
        ),
    )
    calls: list[list[str]] = []

    def runner(command):
        """Runs nothing and writes the run directory the step would have written."""
        calls.append(list(command))
        tag = command[command.index("--tag") + 1]
        (tmp_path / "runs" / TASK / f"20260101-000000_{tag}").mkdir(parents=True, exist_ok=True)
        return 0

    assert main(["--config", str(path)], run=runner) == 0
    assert len(calls) == 2, "no export config, so the chain is the collection and one draw"
    collect, draw = calls
    assert collect[collect.index("--task-config") + 1] == str(base), "the collection is not handed a generated sheet"
    assert MOVED not in collect and str(base) not in draw[draw.index("--task-config") + 1]
    assert draw[draw.index("--task-config") + 1].endswith("task-scene-closer.yml"), "the draw is"
    assert draw[draw.index("--sensor-config") + 1] == str(tmp_path / "sensors.yml"), "and it still states the roles"


def test_only_draws_a_subset_and_an_unknown_tag_is_refused(tmp_path, capsys):
    """`--only` is how a study draws one look without re-running the others; a tag it does not carry is a usage error."""
    assert main(["--config", str(EXAMPLE), "--plan", "--only", "replay-look-8"]) == 0
    printed = capsys.readouterr().out
    assert "replay-look-8" in printed

    assert main(["--config", str(EXAMPLE), "--plan", "--only", "nope"]) == 2
    assert "--only names ['nope']" in capsys.readouterr().err


def test_the_examples_sheet_is_a_pipeline_a_run_would_take():
    """`examples/collect-variants` is the shipped sheet, and it names the two files beside it rather than copies."""
    read = read_variants_config(EXAMPLE)
    assert read.block.episodes == 4
    assert [variant.tag() for variant in read.block.variants] == ["replay-look-7", "replay-look-8"]
    assert read.resolve(read.block.task).is_file()
    assert read.resolve(read.block.sensor).is_file()
    assert read.resolve(read.block.export).is_file()
    assert CollectVariantsCfg(task="x", variants=(VariantCfg(seed=1),)).out == "runs", "the default output root"
