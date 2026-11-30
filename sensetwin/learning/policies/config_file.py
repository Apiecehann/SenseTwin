"""Loading a model configuration from a YAML file the user names — ``tools/train_task.py --model-config model.yml``.

A training run's model has always been stated by flags. This module adds the other way to state one: a file. It exists
for the same reason the task tier's does (:mod:`tasks.config_file`) — so that a sweep is a set of files rather than a set
of edits, and so that the architecture a checkpoint was trained from can be read by someone who did not write the
command line. The mechanism is Module 01's (:mod:`deps.settings`, `docs/01-dependencies` §5) and this is the model
tier's half of it, as :mod:`tasks.config_file` is the task tier's.

**A model file names which model it configures** (:data:`MODEL_KEY`) — ``act`` or ``dp``, a word from
:data:`policy.registry.MODEL_CONFIGS` — because that word is what resolves to a class, and every other key is a field of
that class. So a file states ``chunk_size`` and not ``--chunk``, ``hidden_dim`` and not ``--hidden-dim``; and because it
is the *class* that is being spoken to, a file can state a field no flag reaches (``pre_norm``, ``beta_end``,
``embed_dim``), which is a field a run had no way to state before. A field the class declares no default for —
``observation_dim``, ``action_dim`` — is supplied where the model is built, from the dataset, and a file that states one
is refused rather than shadowed.

**The sensor side is one block, and this module places it** (:data:`SENSORS_KEY`). ACT keeps its sensor side as four
flat fields (``cameras``, ``backbone``, ``pretrained``, ``encoders``) and Diffusion Policy as one
:class:`policy.encoders.SensorsCfg`, so a file that had to speak each class's own shape would be two vocabularies for
one statement. It states one block, typed against ``SensorsCfg``, and :meth:`ModelConfigFile.build` puts it where the
class being built keeps it — which is why the block is the *only* spelling of the sensor side a run has: the tool has no
camera or encoder flag at all (`tools/train_task.py`).

**Which views a model reads is stated here.** The block names them (``sensors: {cameras: [wrist, scene]}``) — that is
the model's own input axis, and it is the list :class:`policy.checkpoint.CheckpointIdentity` gates a load on — and it
names what reads each one. A run that names no model file therefore trains a model with no sensed input: a checkpoint's
pictures are in the sheet it was trained from, and nowhere else. A *run's* cameras are a different statement and a
different file: what a sensor is — its lens, its resolution, where it stands — belongs to the task config, and which of
them a run carries and what each is for is the sensor file's (`docs/02-tasks` §6a, `docs/04-hardware` §4).

Two fields are the run's *unless the file states them*, and they are the two whose flag default is not the class's own:
the horizon (``--chunk``'s default is the dataset's coding chunk) and a denoiser's sampling seed (the run's ``--seed``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sensetwin.sim.deps.settings import ConfigFileError, build, read_settings
from sensetwin.learning.policies.encoders import SensorsCfg
from sensetwin.learning.policies.registry import MODEL_CONFIGS, MODEL_POLICIES

__all__ = ["FLAT_SENSOR_FIELDS", "MODEL_KEY", "SENSORS_KEY", "ConfigFileError", "ModelConfigFile", "read_model_config"]

MODEL_KEY = "model"
"""Reserved top-level key: the model word the file configures, one of :data:`policy.registry.MODEL_CONFIGS`."""

SENSORS_KEY = "sensors"
"""Reserved top-level key: the one block stating the sensor side, wherever the model's class keeps it."""

FLAT_SENSOR_FIELDS: tuple[str, ...] = ("cameras", "backbone", "pretrained", "encoders")
"""The fields ACT flattens its sensor side into [-] — refused at the top level, because :data:`SENSORS_KEY` is it.

A file that states them would be stating the sensor side twice, once in the shape ACT happens to store it in and once in
the shape every model is asked for. The flat fields are a *storage* decision of one class and not a vocabulary a run
should have to know, so the refusal names the block instead.
"""


@dataclass(frozen=True, slots=True)
class ModelConfigFile:
    """A read model file: the model it names, the settings it sets, and its sensor block.

    Attributes:
        path: The file it was read from, as it was named by the caller.
        model: The model word its ``model:`` key names, one of :data:`policy.registry.MODEL_CONFIGS`.
        settings: The rest of the mapping, as read, without the reserved keys — nested blocks are still plain mappings
            here, and are typed against the model's own class by :meth:`build`.
        sensors: The ``sensors:`` block as read, or an empty mapping when the model reads no sensed array.
    """

    path: Path
    model: str
    settings: dict[str, Any]
    sensors: dict[str, Any]

    def config_class(self) -> type:
        """Returns the configuration class the file's model word resolves to.

        Returns:
            The class, from :data:`policy.registry.MODEL_CONFIGS`.
        """
        return MODEL_CONFIGS[self.model]

    def sensors_cfg(self) -> SensorsCfg:
        """Returns the sensor side this file states, typed.

        Returns:
            The block. It is the *only* statement of the model's sensor side: which camera views the model reads and
            what reads each one are fields of it, and the tool has no flag for either (`tools/train_task.py`).

        Raises:
            ConfigFileError: If the encoders name a view the model's cameras do not hold, or the block is refused by
                ``SensorsCfg``.
        """
        return build(SensorsCfg, self.sensors, self.path)

    def cameras(self) -> tuple[str, ...]:
        """Returns the camera views the block names, typed, or ``()`` when it names none.

        The model's own input axis, and the list :class:`policy.checkpoint.CheckpointIdentity` gates a load on:
        ``policy.data.samples_from`` is what reads frames, so the list has to be resolved *before* the dataset is cut.
        """
        return tuple(self.sensors_cfg().cameras)

    def build(
        self,
        *,
        observation_dim: int,
        action_dim: int,
        chunk_size: int,
        seed: int,
    ) -> Any:
        """Builds the model configuration the file describes, with the fields the dataset and the run supply.

        Args:
            observation_dim: Input observation channels [-], from the dataset.
            action_dim: Action channels the model answers [-], from the dataset.
            chunk_size: Actions per answer [control steps] — ``--chunk``'s own resolution, which is the dataset's
                coding chunk unless the flag or the file states one.
            seed: The run's seed [-]; a diffusion policy's sampler is seeded from it.

        Returns:
            The configuration, of the type :meth:`config_class` names.

        Raises:
            ConfigFileError: If a setting is unknown, wrongly typed, overwritten by the class, or if a field the run
                supplies is stated twice.
        """
        cls = self.config_class()
        sensors = self.sensors_cfg()
        declared = getattr(cls, "__dataclass_fields__", {})
        placement: dict[str, Any] = (
            {SENSORS_KEY: sensors}
            if SENSORS_KEY in declared
            else {
                "cameras": sensors.cameras,
                "backbone": sensors.backbone,
                "pretrained": sensors.pretrained,
                "encoders": sensors.encoders,
            }
        )
        filled: dict[str, Any] = {
            "observation_dim": int(observation_dim),
            "action_dim": int(action_dim),
            **placement,
        }
        # The two fields whose class default is not what this run means by them: stated here, the file wins; not
        # stated, the run's own value is the one the flag path would have used.
        for key, value in (("chunk_size", int(chunk_size)), ("sample_seed", int(seed))):
            if key in declared and key not in self.settings:
                filled[key] = value
        return build(cls, self.settings, self.path, filled=filled)


def read_model_config(path: str | Path) -> ModelConfigFile:
    """Reads a model file: the YAML, its shape, and the model it names. **Imports no simulator.**

    Args:
        path: The file to read.

    Returns:
        The read file, with its blocks still untyped.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, does not hold a mapping, does not name a model with
            :data:`MODEL_KEY`, names a model nothing builds, or states its sensor side as flat fields.
    """
    source, data = read_settings(path)
    if MODEL_KEY not in data:
        raise ConfigFileError(source, "", f"does not name its model; it needs a top-level '{MODEL_KEY}:' key")
    word = data[MODEL_KEY]
    if not isinstance(word, str) or not word:
        raise ConfigFileError(source, MODEL_KEY, f"is {word!r}, and a model file names a model this tool can build")
    if word not in MODEL_CONFIGS:
        declared = sorted(set(MODEL_POLICIES) - set(MODEL_CONFIGS))
        raise ConfigFileError(
            source,
            MODEL_KEY,
            f"is {word!r}, and this repository builds {sorted(MODEL_CONFIGS)}"
            + (f"; {declared} is declared and is not built" if declared else ""),
        )
    settings = {key: value for key, value in data.items() if key not in (MODEL_KEY, SENSORS_KEY)}
    # ACT is the model whose sensor side is four flat fields; for any other model those names are simply not settings,
    # and the class's own "is not a setting of ..." refusal is the better message. Here the field *does* exist, so the
    # refusal has to say where the sensor side belongs instead.
    flat = sorted(set(settings) & set(FLAT_SENSOR_FIELDS)) if word == "act" else []
    if flat:
        raise ConfigFileError(
            source,
            flat[0],
            f"is how ACT stores one field of its sensor side and not how a file states it; the whole side is one "
            f"'{SENSORS_KEY}:' block ({', '.join(FLAT_SENSOR_FIELDS)}), and this module puts it where the class keeps it",
        )
    sensors = data.get(SENSORS_KEY) or {}
    if not isinstance(sensors, Mapping):
        raise ConfigFileError(source, SENSORS_KEY, f"holds {type(sensors).__name__}, and the sensor side is a block")
    return ModelConfigFile(path=source, model=word, settings=settings, sensors=dict(sensors))
