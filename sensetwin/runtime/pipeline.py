"""One study's whole two-step pipeline, as a file: collect once, draw each variant, export each dataset.

The two-step split is what this module is for (`docs/envs/README.md` for a state-only collection, `docs/learning/recording/README.md`
for drawing one again). A physical control step costs **86.8 ms** and a replay tick **2.18 ms**
(`tests/integration/test_pose_replay.py`), so a study that wants N looks of one collection pays the physics **once** and
the drawing N times — where collecting a run per look would pay the physics N times to produce the same trajectories.

**The pipeline is a statement, not a script.** What is collected, which looks are drawn from it and how each one is
exported are three decisions that belong together and that a reader has to be able to see at once; the order they run in
is the only thing the tool adds. So this is a config like the task's and the camera's, read by
``tools/collect_variants.py``, and every *step* is still the tool that owns it — a driver that re-implemented the
collection would be a second answer to what a run is.

**A variant is a tag plus a draw.** :attr:`VariantCfg.seed` is the appearance seed a replay draws under, and
:attr:`VariantCfg.camera` moves any sensor the base task config defines — a placement is a *param* of the sensor the task
states (`docs/sensors_and_calibration.md`), so a variant that moves a camera is drawn from a generated task config. Everything else
about a variant is the same task, the same collection and the same export, which is what makes the variants comparable:
one physical run, N looks, N datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sensetwin.config.settings import build, read_settings

__all__ = ["CameraPlacementCfg", "CollectVariantsCfg", "CollectVariantsFile", "VariantCfg", "read_variants_config"]


@dataclass(frozen=True, slots=True)
class CameraPlacementCfg:
    """Where one view's camera stands for one variant: the view's own name, and the eye it is moved to.

    A *list* of these rather than a mapping keyed by view, because a file cannot know the camera names — they belong to
    the task sheet that declares the sensors (`docs/envs/README.md`) — so each entry says which view it is for instead of
    being keyed by one. That is ``sensetwin.sensors.views``' own shape for the same reason, and it is also what gives a
    mistyped view name a place to be reported.

    Attributes:
        view: The camera view this entry is about, by the name the base task config declares it under — the ``name`` of
            one camera entry of its ``sensors:`` block. Empty is refused: a placement that named no view would be a
            setting nobody could place.
        eye: The optical centre this variant puts that view's camera at [m], in the frame the view's **mount** is fixed
            in (`docs/sensors_and_calibration.md`): the hand's frame for a wrist camera, the world for a fixed one. Empty means the
            task's own placement stands, which is the mount's own unless the task sheet moved it.
    """

    view: str = ""
    eye: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Checks the one thing this entry is: a view with an eye, and an eye of three numbers."""
        if not str(self.view).strip():
            raise ValueError("a camera placement is for one view, so it names it (view)")
        if not self.eye:
            return
        if isinstance(self.eye, (str, bytes)) or len(tuple(self.eye)) != 3:
            raise ValueError(
                f"camera {self.view!r} is placed at {self.eye!r}: an eye is three numbers [m], in the frame that "
                f"view's mount is fixed in"
            )


@dataclass(frozen=True, slots=True)
class VariantCfg:
    """One look: the appearance seed a replay draws under, and where its cameras stand.

    Attributes:
        name: What the variant is called, and the tag its run directory and its dataset carry [-]. Empty means "after
            its seed", which is what ``tools/replay_render.py`` names a variant by when it is left alone: the seed *is*
            the variant, and a name that hid it would make two runs impossible to compare without decoding the name.
        seed: The appearance seed this variant draws under, or ``None`` for a variant that draws nothing and re-draws
            the scene's own look. The same seed is the same look.
        camera: The cameras this variant moves, in panel order [-]. A view this does not name keeps the base task
            config's placement, which is the mount's own unless that sheet moved it, and a view it does name keeps the
            task's **aim** and roll: a variant changes where a camera stands and not what it is pointed at. This is the
            second variant axis — a study that holds the light and moves the camera is this one field.
    """

    name: str = ""
    seed: int | None = None
    camera: tuple[CameraPlacementCfg, ...] = ()

    def tag(self) -> str:
        """Returns the tag this variant's run directory carries [-]: its name, or the replay tool's own seed tag."""
        if self.name:
            return self.name
        return "replay-recorded-look" if self.seed is None else f"replay-look-{int(self.seed)}"

    def moved(self) -> dict[str, tuple[float, ...]]:
        """Returns the views this variant moves, keyed by view name [-]."""
        return {entry.view: tuple(entry.eye) for entry in self.camera if entry.eye}


@dataclass(frozen=True, slots=True)
class CollectVariantsCfg:
    """A study's whole pipeline: what to collect, which looks to draw from it, and how to export them.

    Every field is stated by the file, so a pipeline is reproducible from the sheet plus the tools it names: the two
    files it points at and the numbers below are the whole of what a run of it decides.

    Attributes:
        task: The task config file the scene is built from, by relative path — the same file
            ``tools/replay_render.py --task-config`` is given, because a replay draws a run again in the scene it was
            made in and a different file would be a different scene.
        sensor: The roles of the run's sensors, by relative path, or ``None`` for the task's own cameras. It is the
            *base* statement and it says what each sensor is *for* — which are built and observed, which are recorded
            only (`docs/sensors_and_calibration.md`) — while the params themselves, a placement included, are the task sheet's. A
            state-only collection records the views it would have carried so a later drawing knows what to rebuild
            (`--no-camera`); a variant that moves a camera is drawn from a copy of the task sheet with that param set.
        episodes: How many episodes the collection spends [-].
        num_envs: Environments in flight at once [-], i.e. episodes per wave.
        max_steps: Hard cap on environment steps for the collection [-].
        seed: The instance seed the collection runs with [-]. It is the **physics** draw; a variant's own seed is the
            appearance draw, and the two are separate on purpose — the layout is a function of one and the look of the
            other, so every variant of one pipeline sees the same trajectories.
        physics_preset: The named resolution the collection is built at [-].
        variants: The looks to draw from the collection, in the order they are drawn [-].
        export: The export config file each variant's dataset is written through, by relative path
            (:mod:`export.config`), or ``None`` to write no datasets at all — a pipeline that only wants its recordings
            drawn.
        out: The directory the collection and the variants are created under [-].
    """

    task: str = ""
    sensor: str | None = None
    episodes: int = 8
    num_envs: int = 8
    max_steps: int = 2000
    seed: int = 3
    physics_preset: str = "precise"
    variants: tuple[VariantCfg, ...] = ()
    export: str | None = None
    out: str = "runs"

    def __post_init__(self) -> None:
        """Checks what a driver can check without running anything: it has a task, and something to draw, once each."""
        if not str(self.task).strip():
            raise ValueError(
                "a variant pipeline needs the task config file its scene is built from (task); a collection with no "
                "task is a run of nothing, and a replay would have no scene to draw in"
            )
        for name in ("episodes", "num_envs", "max_steps"):
            if isinstance(getattr(self, name), bool) or int(getattr(self, name)) < 1:
                raise ValueError(f"{name} is a positive whole number; got {getattr(self, name)!r}")
        if not self.variants:
            raise ValueError(
                "variants is empty, and a two-step collect exists to draw one collection several ways: name at least "
                "one variant (a seed alone is one), or run tools/run_task.py directly for a collection nobody re-draws"
            )
        tags = [variant.tag() for variant in self.variants]
        twice = sorted({tag for tag in tags if tags.count(tag) > 1})
        if twice:
            raise ValueError(
                f"variants {twice} name the same tag twice; a variant is one run directory, so two of them would "
                f"overwrite each other. Give them names, or seeds that differ"
            )
        for variant in self.variants:
            seen = [entry.view for entry in variant.camera]
            twice = sorted({view for view in seen if seen.count(view) > 1})
            if twice:
                raise ValueError(
                    f"variant {variant.tag()!r} places {twice} twice; a camera stands in one place, not two. One "
                    f"entry per view it moves"
                )


@dataclass(frozen=True, slots=True)
class CollectVariantsFile:
    """A read pipeline file: the block it states, the keys the file itself names, and where its paths resolve.

    Attributes:
        path: The file it was read from, as it was named by the caller.
        block: The :class:`CollectVariantsCfg` it describes, typed and checked.
        stated: The keys the file names [-], which a caller compares against the fields it also states on its own
            command line: one setting has one home.
    """

    path: Path
    block: CollectVariantsCfg
    stated: tuple[str, ...]

    def resolve(self, name: str | None) -> Path | None:
        """Returns a path the file names, resolved against the file's own directory.

        A pipeline file names its siblings relatively — ``move-cup.yml`` beside it — because a sheet and the files it
        points at travel together, and a path resolved against the working directory instead breaks the moment the study
        is run from anywhere but the repository root.

        Args:
            name: The path the file states, or ``None``.

        Returns:
            The resolved path, or ``None`` when the field was not stated.
        """
        if name is None:
            return None
        candidate = Path(name)
        return candidate if candidate.is_absolute() else (self.path.parent / candidate).resolve()


def read_variants_config(path: str | Path) -> CollectVariantsFile:
    """Reads a pipeline file: the YAML, its shape, and the block it describes.

    Args:
        path: The file to read.

    Returns:
        The read file.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, does not hold a mapping, names a setting the block does
            not declare, or states one the block refuses — no task, no variants, two variants with one tag, or a camera
            override that is not a placement.
    """
    source, data = read_settings(path)
    block = build(CollectVariantsCfg, data, source)
    return CollectVariantsFile(path=source, block=block, stated=tuple(data))
