"""Loading a task config from a YAML file the user names — ``--task-config full.yml``.

A run's task config has always come from a **Python class** (:mod:`tasks.registry` resolves an id to one). This module
adds the other way to name one: a file. It exists so that a sweep is a set of files rather than a set of edits — the
data-generation knobs in :class:`tasks.cfg.SensorsCfg` and the geometry in the move-cup config are the first two things
this is for — and so that the settings a run was made with can be read by someone who did not write the code.

**The mechanism is Module 01's** (:mod:`deps.settings`, `docs/01-dependencies` §5): the YAML, the strict loader, the
type-and-refuse rules — including the frozen blocks the model tier's configurations need — and the "did it land" check
are one implementation, shared with :mod:`policy.config_file` and :mod:`hardware.sensors.views`. This module is the task
tier's half of it, and what it adds is exactly two things:

* the reserved top-level key :data:`TASK_KEY` — a task config file names **which** task it configures, because a
  registered id is what resolves to a class, and everything under the key is a field of that class;
* :func:`read_task_config`, which answers "which task, which settings" from YAML and the registry alone, importing no
  simulator — so a sweep's files can be checked before GPU time. :meth:`TaskConfigFile.build` is the half that imports
  the class.

The rules a file obeys are stated once, in :mod:`deps.settings`. The one that decides how this is implemented: a file is
a **constructor call**, not a mutation of a built config, so ``__post_init__`` derives from the file's own numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sensetwin.sim.deps.settings import ConfigFileError, build, read_settings
from sensetwin.envs.registry import load_cfg, registration

__all__ = ["TASK_KEY", "ConfigFileError", "TaskConfigFile", "load_task_config", "read_task_config"]

TASK_KEY = "task"
"""Reserved top-level key: the registered task id the file configures. Every other key is a field of that config."""


@dataclass(frozen=True, slots=True)
class TaskConfigFile:
    """A read config file: the task it names, and the settings it sets.

    Attributes:
        path: The file it was read from, as it was named by the caller.
        task_id: The registered task id its ``task:`` key names.
        settings: The rest of the mapping, as read — nested blocks are still plain mappings here, and are typed
            against the config class by :meth:`build`.
    """

    path: Path
    task_id: str
    settings: dict[str, Any]

    def build(self) -> Any:
        """Returns the task config this file describes. **Imports the simulator.**

        Returns:
            The config instance, built through its own class so that every derived field follows from the settings.

        Raises:
            ConfigFileError: If a setting is unknown, wrongly typed, or overwritten by the class it is set on.
        """
        return build(load_cfg(self.task_id), self.settings, self.path)


def read_task_config(path: str | Path) -> TaskConfigFile:
    """Reads a config file: the YAML, its shape, and the task id it names. **No simulator is imported.**

    Args:
        path: The file to read.

    Returns:
        The read file, with ``settings`` still untyped.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, does not hold a mapping, does not name a task with
            :data:`TASK_KEY`, or names an id that is not registered.
    """
    source, data = read_settings(path)
    if TASK_KEY not in data:
        raise ConfigFileError(source, "", f"does not name its task; it needs a top-level '{TASK_KEY}:' key")
    task_id = data[TASK_KEY]
    if not isinstance(task_id, str) or not task_id:
        raise ConfigFileError(source, TASK_KEY, f"is {task_id!r}, and a config file names a registered task id")
    try:
        registration(task_id)
    except KeyError as exc:
        raise ConfigFileError(source, TASK_KEY, str(exc)) from None
    return TaskConfigFile(path=source, task_id=task_id, settings={k: v for k, v in data.items() if k != TASK_KEY})


def load_task_config(path: str | Path) -> Any:
    """Reads a config file and builds the task config it describes.

    Args:
        path: The file to read.

    Returns:
        The task config instance.

    Raises:
        ConfigFileError: If the file cannot be read, or a setting in it cannot be applied.
    """
    return read_task_config(path).build()
