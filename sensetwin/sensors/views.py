"""Which role each of a task's sensors plays in a run — the sensor half as a file.

``tools/run_task.py --sensor-config FILE`` takes one statement from a YAML file instead of flags: for every sensor the
task *declares*, what this run does with it. It is one of the three concern files a run is stated by — the task's is
:mod:`tasks.config_file` (`docs/envs/README.md`) and a model's is :mod:`policy.config_file` (`docs/learning/policies/README.md`) — and
like those it is read by Module 01's settings mechanism (:mod:`deps.settings`, `docs/config/README.md`): a file is a
list of settings, and everything it does not name keeps the value the class declares.

**The task declares a sensor and this file gives it a role.** A sensor's *name*, its *kind* and the fields that kind
declares are the task config's, one entry in its ``sensors:`` block (`docs/envs/README.md`). Those are facts about the robot
and the scene the task is written as, so they are stated once, with the task. What a *study* decides is which of those
sensors it carries and what each is for, which is a role, stated by the sensor's own name::

    roles:
      - {name: wrist, role: observe}   # built, its frames enter the MDP and are recorded
      - {name: scene, role: record}    # built and recorded, and not an observation

**A role entry names its own sensor**, which is why the block is a *list* and not a mapping: the sensor names belong to
the task that declares them and a file cannot be keyed by them, because a mapping's keys are the class's own — so each
entry says which sensor it is about, and the order of the entries is the order the run carries them in: the panel order
of a recording, and the axis order of the observation group.

**A kind that offers no role is not this file's business.** The contact sensor's jaw forces are the controller's grip
check, not a model's input, so a contact sensor is built because it was declared; a role stated for one is refused by name
rather than dropped. The two roles are the camera kind's, and they are the whole vocabulary
(:data:`sensetwin.sensors.kinds.ROLES`): :data:`ROLE_OBSERVE` is a sensor that is built, whose frames are recorded *and*
enter the MDP as the camera observation group (`docs/envs/README.md`); :data:`ROLE_RECORD` is one that is built and
recorded and is not an observation — a picture a model does not read is still one a video and an analysis want. A sensor
that offers a role and that this file does **not** name is one this run does not build, so a wrist-only study is one role
entry rather than a comment about a line it deleted.

What a role *means* to the rest of the run is one method: :meth:`ViewsConfigFile.apply` selects and re-roles the task
config's own entries — the sensors whose kind offers roles, in the file's order, and the others left exactly as declared
— so "which sensors, and which of them the MDP sees" has one implementation and one meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sensetwin.config.settings import build, read_settings
from sensetwin.sensors.kinds import ROLES, ROLE_OBSERVE, ROLE_RECORD

__all__ = [
    "ROLE_FIELDS",
    "ROLE_OBSERVE",
    "ROLE_RECORD",
    "ROLES",
    "ViewRoleCfg",
    "ViewsCfg",
    "ViewsConfigFile",
    "read_views_config",
]

ROLE_FIELDS: tuple[str, ...] = ("sensors",)
"""The task-config field a stated role lands in [-]: the sensor block (`docs/envs/README.md`).

Named here rather than written out in the runner because "one setting, one home" is checked per *field* and the file's
word is not the config's: a file states a *role*, and a role is a statement about the task's own sensor entries
(:meth:`ViewsConfigFile.task_fields`).
"""


@dataclass(frozen=True, slots=True)
class ViewRoleCfg:
    """One sensor's role, as a file states it: which sensor, and what this run does with it.

    Attributes:
        name: The sensor's own name, as the task declares it — one of the names its ``sensors.entries`` carries. It is
            the entry's field that has no default, which is what makes a file state it: a role that named no sensor would
            be a setting nobody could place.
        role: One of :data:`ROLES`, and one the sensor's own *kind* offers. ``observe`` builds the sensor, records its
            frames and puts them in the MDP; ``record`` builds it and records its frames only. Stated rather than
            defaulted, because the role *is* the entry: ``{name: wrist}`` would be a sensor a reader has to guess the
            purpose of.
    """

    name: str
    role: str

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("a role entry is for one sensor, so it names it (name)")
        if self.role not in ROLES:
            raise ValueError(
                f"a role is one of {list(ROLES)}; got {self.role!r}. {ROLE_OBSERVE!r} is a sensor whose frames enter "
                f"the MDP and are recorded, {ROLE_RECORD!r} is one that is built and recorded and is not an observation"
            )


@dataclass(frozen=True, slots=True)
class ViewsCfg:
    """The sensors a run carries and the role of each, as a file states it.

    An empty field keeps what the task config declares rather than clearing it, which is what makes a role file a
    statement *about* the task's sensors rather than a second declaration of them: a task that declares two cameras stays
    a two-camera task, and a file that states one role decides which of them this run carries.

    Attributes:
        roles: One :class:`ViewRoleCfg` per sensor this run carries, in panel order [-]. Empty keeps every sensor the
            task declares, with the roles the task's own entries state.
    """

    roles: tuple[ViewRoleCfg, ...] = ()

    def __post_init__(self) -> None:
        seen = [entry.name for entry in self.roles]
        twice = sorted({name for name in seen if seen.count(name) > 1})
        if twice:
            raise ValueError(f"states a role for {twice} twice; one sensor plays one role in a run, not two")

    @property
    def names(self) -> tuple[str, ...]:
        """The sensors this run carries, in panel order [-]: every sensor the file states a role for."""
        return tuple(entry.name for entry in self.roles)

    @property
    def observe(self) -> tuple[str, ...]:
        """The sensors whose frames enter the MDP, in axis order [-]: the ones whose role is ``observe``."""
        return tuple(entry.name for entry in self.roles if entry.role == ROLE_OBSERVE)


@dataclass(frozen=True, slots=True)
class ViewsConfigFile:
    """A read role file: the block it states, and the keys it stated.

    Attributes:
        path: The file it was read from, as it was named by the caller.
        block: The :class:`ViewsCfg` it describes, typed and checked.
        stated: The top-level keys the file itself names [-]. The runner compares them against a task config that states
            the same field, because one setting has one home — a task config that states ``sensors`` and a role file that
            states ``roles`` are one statement written twice.
    """

    path: Path
    block: ViewsCfg
    stated: tuple[str, ...]

    def task_fields(self) -> tuple[str, ...]:
        """Returns the task-config fields this file's own keys state [-].

        The runner refuses a *role* a task config states and this file states too — one setting has one home — and the
        comparison is per **statement** rather than per field, because the file's word is not the config's: a file states
        a *role*, and a role lands in the task config's sensor block (`docs/envs/README.md`). So this is the answer to
        "which config field does this file's statement land in", and it is also the guard for a file that states nothing
        — a file with no ``roles`` key lands in nothing and is not compared at all. What the two files may each state
        without overlapping is the split the shipped pair is: a task sheet states what a sensor *is*
        (``sensors.entries``) and this file states what each one is *for*.
        """
        return ROLE_FIELDS if "roles" in self.stated else ()

    def apply(self, cfg: Any) -> tuple[str, ...]:
        """Writes the roles into a task config, in place, and returns the sensors the config then carries.

        The task config's sensor entries are selected and re-roled: the sensors whose kind offers roles are kept in the
        file's order with the role it states, and a sensor whose kind offers none is left exactly as the task declared it,
        because this file has no statement to make about it. Every reader then sees one list — the entries — so a role has
        one implementation rather than a vocabulary of its own, and a file that states no role leaves the config as it
        is.

        Args:
            cfg: The task config, already built and not yet used to build anything.

        Returns:
            The sensors the config carries after this, in panel order [-].

        Raises:
            ValueError: If the block states a role for a sensor the task does not declare, or names one whose kind offers
                no role, or the config declares no sensor block at all. All three checks are here rather than in the
                block, because only the config knows which sensors the task declares and what kinds they are.
        """
        sensors = getattr(cfg, "sensors", None)
        if sensors is None:
            # A config with no sensor block cannot be given one: `sensors` is the task's own field, and a role for a
            # sensor a task does not declare is a role that would never land.
            raise ValueError(
                f"{type(cfg).__name__} declares no sensor block, and a role file states the roles of the sensors one "
                f"declares; a task that declares no sensor has nothing for a role to be about"
            )
        if not self.block.roles:
            return tuple(entry.name for entry in sensors.entries)
        # What this file may state a role for: the sensors the task declares whose kind offers one. A kind that offers
        # none is built because it was declared, so a role naming it is a statement with nowhere to land.
        selectable = [entry.name for entry in sensors.entries if entry.kind_row().roles]
        for name in self.block.names:
            entry = sensors.entry(name)
            if entry is not None and not entry.kind_row().roles:
                raise ValueError(
                    f"the role file states a role for {name!r}, and a {entry.kind} sensor offers no role; a sensor "
                    f"whose kind offers none is built because it was declared, not because a study asked for it"
                )
        unknown = sorted(set(self.block.names) - set(selectable))
        if unknown:
            raise ValueError(
                f"the role file states a role for {unknown}, which this task does not declare (its sensors are "
                f"{[entry.name for entry in sensors.entries] or 'none'}); a task declares its sensors and this file says "
                f"what each one is for"
            )
        sensors.select(self.block.roles)
        return tuple(entry.name for entry in sensors.entries)


def read_views_config(path: str | Path) -> ViewsConfigFile:
    """Reads a role file: the YAML, its shape, and the block it describes.

    Args:
        path: The file to read.

    Returns:
        The read file.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, does not hold a mapping, names a setting the block does
            not declare, or states one the block refuses — a role that is not one of :data:`ROLES`, an entry that names
            no sensor or no role, or a sensor named twice.
    """
    source, data = read_settings(path)
    return ViewsConfigFile(path=source, block=build(ViewsCfg, data, source), stated=tuple(data))
