"""A YAML file that sets a config class's fields, one setting at a time — the file half of the config mechanism.

Module 01 owns the config mechanism (`docs/01-dependencies` §5): a schema is a ``@configclass`` — or one of this
repository's own frozen ``@dataclass`` statements, which the model tier declares its configurations as — and a caller
builds one by naming the fields it changes. This module is the other caller: **a file**. It is what
:mod:`tasks.config_file` and :mod:`policy.config_file` are two halves of, and it knows nothing about a task or a model:
a caller hands it a class and a mapping, and it either returns the config or says which setting is wrong.

**A settings file is a list of settings, not a serialisation of a resolved config.** It names the fields to change;
everything it does not name keeps the value the class declares. A run's ``config.json`` is the *resolved* tree and is
deliberately not one of these: it carries derived fields and the fields the instance owns, so feeding it back would be
refused.

**The file is applied through the class's own constructor**, so it cannot produce a config that Python could not. That
is not a detail: ``MoveCupCfg.__post_init__`` derives the grasp geometry from the spawn mode, and doing this by editing
a built instance instead would leave the cube's numbers behind on a proxy run — measured, a proxy built from a file or
from ``MoveCupCfg(cup_spawn_mode="proxy")`` reads ``grasp_z_offset`` **0.0812**, ``side_grasp_height`` **0.0** and
``gripper_closed_q`` **0.026**, against **0.05373**, **0.007** and **0.026** for the in-place edit. The width follows
because it is rebound unconditionally; the two ``None``-sentinel fields do not, which is the whole reason this module
builds rather than mutates.

The rules, and each one is a refusal rather than a guess:

* an unknown setting is an error that names the fields the block does have — a typo cannot be a no-op;
* a setting whose value the class overwrites is an error too, because a file that silently loses half its settings is
  worse than one that fails (``decimation`` is written by the instance, ``gripper_closed_q`` is derived from the object,
  and the play variant pins ``target_cup`` and ``placement_side``);
* a wrong type is an error, except that YAML has **one number type**: an integer is read as a float where the config
  declares one, so ``length_s: 22`` and ``length_s: 22.0`` are the same setting;
* a mapping is **merged** into the declared block, key by key, so ``rewards: {grasp: {weight: 2.0}}`` keeps the term's
  other parameters; where the class declares ``null`` there is nothing to merge into, so the field's own **annotation**
  is the type source instead: a mapping is merged into a fresh instance of the one block class it names, a scalar is
  typed against the member whose shape it fits, and a value no member matches is refused rather than written through
  untyped (``scene.vase: 3`` is an error, not an integer a scene meets later);
* a **list of mappings** is a list of blocks, and it is read as one block per entry when the class declares that field as
  a tuple of one block class — ``encoders: [{source: wrist, name: timm}]`` is one
  :class:`policy.encoders.EncoderCfg` per entry, each typed against that class's own declared fields. A list that holds
  a mapping anywhere else is refused: a list of blocks has to say *which* block class it holds;
* ``null`` means the class default, and is refused on a setting that declares a value;
* a callable (an MDP ``func``, or a class) is refused: a file sets settings, not code;
* a duplicated key is refused, because YAML's own answer is to keep the last one silently.

What a caller does with it is two calls: :func:`read_settings` for the light half (YAML and shape, no class imported) and
:func:`build` — or :func:`settle` and :func:`verify` separately, for a caller that assembles the constructor's arguments
itself because part of them comes from somewhere other than the file (:mod:`policy.config_file`).

**What lives where.** This file keeps the import path every caller already uses, the ``__all__`` below, and the
three calls a caller makes (:func:`settle`, :func:`build`, :func:`verify`); every name that was importable from
here still is, re-exported among the imports below. ``deps/settings_error.py`` holds the refusal every half raises
(:class:`ConfigFileError`) and the words it is phrased in (``_kind``, ``_names``); ``deps/settings_reading.py``
the light half (:func:`read_settings` and the strict loader); ``deps/settings_types.py`` the engine that types one
setting against the value its class declares (``_settle``, ``_merge``, ``_blocks``, ``_convert``).
"""

from __future__ import annotations

import copy
import dataclasses
import types
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

import yaml

__all__ = ["ConfigFileError", "build", "read_settings", "settle", "verify"]

from deps.settings_error import (
    ConfigFileError,
    _MAX_NAMED,
    _is_config,
    _is_config_class,
    _kind,
    _name,
    _names,
)
from deps.settings_reading import (
    _DuplicateKey,
    _StrictLoader,
    _construct_mapping,
    read_settings,
)
from deps.settings_types import (
    _UNKNOWN,
    _annotated_block,
    _annotated_value,
    _blocks,
    _convert,
    _declared,
    _element_class,
    _entry_declared,
    _fits,
    _frozen,
    _hint,
    _member,
    _members,
    _merge,
    _required,
    _sample,
    _settle,
    _typeable,
)


def settle(cls: type, settings: Mapping[str, Any], source: str | Path) -> dict[str, Any]:
    """Returns the constructor arguments a file's settings are, typed against the class that declares them.

    The first half of :func:`build`, published for the caller that has to assemble the rest of the arguments itself
    because they come from somewhere the file cannot see — a dataset's observation width, a camera list another file
    states (:mod:`policy.config_file`).

    Args:
        cls: The class the settings are typed against.
        settings: The file's settings, untyped.
        source: File path, for error messages.

    Returns:
        One entry per setting the file names, converted and validated against the value the class declares.

    Raises:
        ConfigFileError: If a setting is unknown, wrongly typed, or has no declared default to be typed against.
    """
    return {key: _settle(cls, key, _declared(cls, key, source), value, source, key) for key, value in settings.items()}


def build(cls: type, settings: Mapping[str, Any], source: str | Path, *, filled: Mapping[str, Any] | None = None) -> Any:
    """Builds the config a file describes, and checks that every setting it names landed.

    Two steps, and both matter. The class is constructed **once**, with the file's settings and whatever the caller
    fills in from elsewhere, so every field the file does not name keeps the class body's value and ``__post_init__``
    derives from the file's numbers. Then the built config is compared against what the file asked for, because a config
    class is free to overwrite a field after it is set — and a setting that did not land must not look like one that did.

    Args:
        cls: The config class the file configures.
        settings: The file's settings, untyped.
        source: File path, for error messages.
        filled: Arguments the caller supplies and the file does not state — a field the class declares no default for is
            exactly one of these. A key stated both here and in the file is the file's error: it is refused by
            :func:`verify` when the two disagree, which is what a caller that fills a *required* field has to say.

    Returns:
        The config instance.

    Raises:
        ConfigFileError: If a setting is unknown, wrongly typed, overwritten by the class, or refused by the config
            class's own ``__post_init__`` for its value.
    """
    kwargs = settle(cls, settings, source)
    overlap = sorted(set(kwargs) & set(filled or {}))
    if overlap:
        raise ConfigFileError(
            source, overlap[0], "is stated by the file and supplied by the caller, and the two cannot be one "
            "setting; leave it out of the file and let the caller's value stand"
        )
    try:
        built = cls(**{**kwargs, **(filled or {})})
    except ValueError as exc:
        # The class's own refusals — a placement side that is not one of the three, a camera view it does not carry, a
        # lens the tier cannot draw — are about the *values* the file set, so they are the file's errors and are said
        # the same way the loader's own are. Reported from here because a file that cannot build must not read as a
        # traceback out of a constructor: everything else about this module is a message with the path in it.
        raise ConfigFileError(source, "", f"these settings are refused by {cls.__name__}: {exc}") from None
    verify(built, settings, kwargs, source)
    return built


def verify(built: Any, settings: Mapping[str, Any], asked: Any, source: str | Path, where: str = "") -> None:
    """Refuses any setting the built config does not hold, so that a no-op cannot look like a setting.

    A config class may overwrite a field after it is set — the instance writes ``decimation``, ``__post_init__`` writes
    the grasp width, and a variant can pin its own identity — and without this check all three are silent.

    Only the keys the file names are compared, one at a time, and that is deliberate: a dict-valued setting that is
    *merged*, like an MDP term's ``params``, is partly rewritten by the class afterwards (``params["closed_q"]`` is the
    derived grip width), so comparing the whole dict would refuse a file for a sibling key it never set. Values are
    compared exactly: a setting that landed is the same object, and one that was derived from it is not.

    Raises:
        ConfigFileError: For the first setting whose value did not survive the build.
    """
    for key, value in settings.items():
        inner = f"{where}.{key}" if where else key
        held = getattr(built, key) if _is_config(built) else built[key]
        wanted = getattr(asked, key) if _is_config(asked) else asked[key]
        if isinstance(value, Mapping):
            verify(held, value, wanted, source, inner)
        elif value is None:
            # null asks for the class default, and got it: whichever value the class derives is the one it declares.
            continue
        elif held != wanted:
            raise ConfigFileError(
                source, inner, f"was set to {wanted!r}, and the built config holds {held!r}; {inner} is derived or "
                f"owned by something else, so a file cannot set it"
            )
