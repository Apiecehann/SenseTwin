"""The export half of a run, as a file: which format, which coordinate space, which action representation.

``tools/run_task.py --export`` and ``tools/convert_run.py`` both decide the same shape, and today they decide it with
command-line flags: the file format the dataset lands in, the space its numbers describe the robot in, the
representation each action is written relative to, and the chunk the relative one anchors on. That is a *study's*
statement rather than a run's — the same choices are made again for every collection and every conversion of one — so it
belongs in a file beside the task config (:mod:`tasks.config_file`) and the sensor file
(:mod:`sensetwin.sensors.views`), which is where a run's other two statements already live.

**What this file deliberately does not state is the observation surface**, and neither does either tool's command line:
which *groups* a recording carries is the task config's own statement (`docs/envs/README.md`) and which *camera views* it
carries is the sensor file's (`docs/sensors/README.md`), so a dataset's observation columns and — where the run keeps them
— its pictures follow from the two sheets a run was already defined by. A dataset is the projection of a recording
(`docs/learning/recording/schema.md`), and a recording holds the surface its task declared.

**The three layers are the point, and the file states all of them in one place.** They combine freely
(:mod:`export`), and the combination *is* the artefact: a joint-absolute HDF5 dataset and an end-effector relative
LeRobot one are two answers to one question, so a config that could state only one layer would put the other two back on
a command line. A file can name several of each, and every combination is written, exactly as repeating the flags does::

    formats: [hdf5, lerobot]
    spaces: [joint, ee]
    representations: [absolute, relative]
    chunk_size: 8

**A field the file does not name keeps what the tool declares**, and the tool's own default is what a run with no file
gets: HDF5, joint space, the absolute representation. So an empty file is not the same as a file that says
``formats: []`` — the first is the tool's default and the second is a question with no answer, refused where it is read.

**One setting, one home.** A tool that is handed both a file and a flag for the same field refuses the pair rather than
deciding which wins (:func:`tools.run_task.export_settings`), which is the rule the task config and the sensor file
already follow: two statements of one thing is a config that reads as if it meant something.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sensetwin.config.settings import ConfigFileError, build, read_settings
from sensetwin.learning.export.representations import ActionRepresentation
from sensetwin.learning.export.spaces import ActionSpace
from sensetwin.learning.export.writers import WRITERS

__all__ = [
    "DEFAULT_EXPORT",
    "ExportCfg",
    "ExportConfigFile",
    "read_export_config",
]


@dataclass(frozen=True, slots=True)
class ExportCfg:
    """What a run states about the datasets it writes.

    Every field has the value the tools default to, so a config that names nothing is a valid one and means "the usual
    export". A field a tool *also* states is refused beside the file rather than merged, because the two would be one
    setting written twice.

    Attributes:
        formats: File formats to write, one dataset per combination, by
            :data:`export.writers.WRITERS`'s own names — ``hdf5``, ``lerobot``, ``zarr``. Empty is refused: a formats
            list with nothing in it is an export that writes no dataset, which is ``--export`` not passed rather than a
            config that says so.
        spaces: Coordinate spaces to export, by :class:`export.spaces.ActionSpace`'s names — which numbers describe the
            robot. Empty is refused, for the same reason.
        representations: Action representations to export, by
            :class:`export.representations.ActionRepresentation`'s names — what each action is written relative to.
        chunk_size: Chunk length the relative representation anchors on [control steps]. Ignored by the other two
            representations, and stated here rather than per representation because one dataset is built per
            combination and the chunk is a property of the relative one alone.
    """

    formats: tuple[str, ...] = ("hdf5",)
    spaces: tuple[str, ...] = ("joint",)
    representations: tuple[str, ...] = ("absolute",)
    chunk_size: int = 1

    def __post_init__(self) -> None:
        """Types every name against the registry it belongs to, so a typo is a config error and not a traceback.

        The three list fields are tuples afterwards, whatever they arrived as: a YAML file gives a list and a command
        line gives a list, both are the same statement, and two configs that say the same thing have to compare equal —
        which a list and a tuple do not.
        """
        for name in ("formats", "spaces", "representations"):
            value = getattr(self, name)
            if not isinstance(value, tuple):
                object.__setattr__(self, name, tuple(value))
        for name, value, allowed in (
            ("formats", self.formats, tuple(sorted(WRITERS))),
            ("spaces", self.spaces, tuple(str(space) for space in ActionSpace)),
            ("representations", self.representations, tuple(str(rep) for rep in ActionRepresentation)),
        ):
            wrong = [entry for entry in value if str(entry) not in allowed]
            if wrong:
                raise ValueError(
                    f"{name} names {wrong}, which this exporter does not carry; it carries {list(allowed)}"
                )
            if not value:
                raise ValueError(
                    f"{name} is empty, and a list with nothing in it is an export with nothing to write: state at "
                    f"least one of {list(allowed)}, or leave the field out to keep the default"
                )
        if isinstance(self.chunk_size, bool) or int(self.chunk_size) < 1:
            raise ValueError(f"chunk_size is a positive whole number of control steps; got {self.chunk_size!r}")


DEFAULT_EXPORT: ExportCfg = ExportCfg()
"""What a run with no export config and no export flags gets [-]: HDF5, joint space, absolute, a chunk of one."""


@dataclass(frozen=True, slots=True)
class ExportConfigFile:
    """A read export file: the block it states, and the keys the file itself names.

    Attributes:
        path: The file it was read from, as it was named by the caller.
        block: The :class:`ExportCfg` it describes, typed and checked.
        stated: The keys the file names [-]. A tool compares them against the fields it also states on its own command
            line, because one setting has one home — a file that sets ``formats`` and a ``--export`` flag are one
            statement written twice.
    """

    path: Path
    block: ExportCfg
    stated: tuple[str, ...]

    def resolve(self, **flags: Any) -> ExportCfg:
        """Returns the export this file and a set of flags describe together, one field at a time.

        The rule the tools share, stated once: a field both sides state is refused by its own name — one setting has one
        home — and a field only one of them states is that one's. A flag passed as ``None`` is not stated, and so is a
        flag whose value is already the field's own: a caller that has to hand the file's value back because a *sibling*
        field was stated by a flag is not stating this one, and neither a value equal to the file's is a second home.

        Args:
            **flags: The fields the caller states on its own command line, keyed by the block's own field names. A
                field passed as ``None`` is not stated.

        Returns:
            The resolved config.

        Raises:
            ConfigFileError: If a field is stated by the file and by the caller at once with different values, or a
                flag names something the block refuses (a format, space or representation this exporter does not carry).
        """
        stated = {name: value for name, value in flags.items() if value is not None}
        unknown = sorted(set(stated) - set(ExportCfg.__dataclass_fields__))
        if unknown:
            raise ValueError(f"resolve() was given {unknown}, which ExportCfg does not declare")
        values: dict[str, Any] = {}
        for name, value in stated.items():
            declared = getattr(self.block, name)
            # A sequence is compared as a sequence and a scalar as itself: `list(8)` is not a comparison, it is a
            # different statement about the field.
            same = (
                list(value) == list(declared)
                if isinstance(value, (list, tuple)) and isinstance(declared, (list, tuple))
                else value == declared
            )
            if name in self.stated and not same:
                raise ConfigFileError(
                    self.path,
                    name,
                    "is stated here and as a flag, and the two cannot be one setting; leave it in one of the two",
                )
            values[name] = declared if name in self.stated else value
        try:
            return replace(self.block, **values)
        except ValueError as exc:
            # The class's own refusals are about the values the *flags* set, so they are the run's usage error and are
            # reported with the file named rather than as a traceback out of a constructor.
            raise ConfigFileError(self.path, "", f"these settings are refused by ExportCfg: {exc}") from None


def read_export_config(path: str | Path) -> ExportConfigFile:
    """Reads an export config: the YAML, its shape, and the block it describes.

    Args:
        path: The file to read.

    Returns:
        The read file.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, does not hold a mapping, names a setting the block does
            not declare, or states one the block refuses — a format, space or representation this exporter does not
            carry, an empty list, or a chunk size that is not a positive whole number of control steps.
    """
    source, data = read_settings(path)
    block = build(ExportCfg, data, source)
    return ExportConfigFile(path=source, block=block, stated=tuple(data))
