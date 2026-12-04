"""Typing one setting against the value the class that declares it ships.

This is the engine :func:`deps.settings.settle` and :func:`deps.settings.build` are the entry points of: a mapping is
merged into the declared block, or into a fresh instance of the block class the field's own annotation names; a list of
mappings is one typed block per entry; and a scalar is converted to the type the class's declared value states. Where
the class states nothing to hold a value to, the refusal is :class:`deps.settings_error.ConfigFileError`.
"""

from __future__ import annotations

import copy
import dataclasses
import types
from collections.abc import Mapping as MappingABC
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

from sensetwin.config.settings_error import ConfigFileError, _is_config, _is_config_class, _kind, _name, _names


_UNKNOWN: Any = object()
"""Returned by :func:`_annotated_value` where the annotation says nothing, i.e. where the untyped reading stands."""


def _declared(cls: type, key: str, source: str | Path, where: str = "") -> Any:
    """Returns a private, fresh copy of the value the class declares for one field.

    ``@configclass`` wraps every class member in a ``default_factory`` that deep-copies it, so this is a copy rather
    than the class attribute itself — which is what lets the loader set a nested block in place without the class, or
    another instance, seeing it.
    """
    field = getattr(cls, "__dataclass_fields__", {}).get(key)
    if field is None:
        raise ConfigFileError(source, where or key, f"is not a setting of {cls.__name__}; it has {_names(cls)}")
    if field.default is not dataclasses.MISSING:
        return copy.deepcopy(field.default)
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    raise ConfigFileError(
        source,
        where or key,
        f"has no declared default on {cls.__name__}, so a file cannot set it; it is supplied where the config is built",
    )


def _member(obj: Any, key: str, source: str | Path, where: str) -> Any:
    """Returns the declared value of one field of a config block, or refuses the setting."""
    if not hasattr(obj, key):
        raise ConfigFileError(source, where, f"is not a setting of {type(obj).__name__}; it has {_names(obj)}")
    return getattr(obj, key)


def _settle(cls: type, key: str, declared: Any, value: Any, source: str | Path, where: str) -> Any:
    """Returns the value a setting takes, given the value its class declares.

    A mapping recurses: into a nested block's own fields, key by key into a declared dict, or — for a field the class
    declares as a tuple of one block class — into one typed block per entry. A field the class declares **nothing** for
    (``None``) is typed against its own annotation instead, which is the only statement of what belongs there; see
    :func:`_annotated_block` and :func:`_annotated_value`. Everything else is one value, typed against what is declared;
    see :func:`_convert`.
    """
    if isinstance(value, Mapping):
        if _is_config(declared):
            return _merge(declared, value, source, where)
        if declared is None:
            hint_members = _members(_hint(cls, key))
            if any(_fits(member, value) for member in hint_members):
                return _annotated_value(cls, key, value, source, where)
            element = _annotated_block(cls, key, source, where)
            try:
                fresh = element()
            except (ValueError, TypeError) as exc:
                raise ConfigFileError(
                    source, where, f"is set from a mapping, and a {element.__name__} cannot be built to merge it "
                    f"into: {exc}"
                ) from None
            return _merge(fresh, value, source, where)
        if isinstance(declared, Mapping):
            merged = dict(declared)
            for inner_key, item in value.items():
                if inner_key not in merged:
                    raise ConfigFileError(
                        source, f"{where}.{inner_key}", f"is not a key of {where}; it has {_names(merged)}"
                    )
                merged[inner_key] = _settle(cls, key, merged[inner_key], item, source, f"{where}.{inner_key}")
            return merged
        raise ConfigFileError(source, where, f"is set to a mapping, and {where} is {_kind(declared)}")
    if (
        isinstance(value, (list, tuple))
        and isinstance(declared, (tuple, list))
        and value
        and all(isinstance(item, Mapping) for item in value)
    ):
        return _blocks(cls, key, value, source, where)
    if declared is None:
        typed = _annotated_value(cls, key, value, source, where)
        if typed is not _UNKNOWN:
            return typed
    return _convert(value, declared, source, where)


def _members(hint: Any) -> tuple[Any, ...]:
    """Returns the members of an annotation, without the ``None`` half [-]: ``float | None`` is ``(float,)``.

    A union is the only annotation this splits; ``list[str]`` is one member and not two, because the file writes a list
    and the element type is not a statement about the setting's own shape.
    """
    if hint is None:
        return ()
    if get_origin(hint) in (Union, types.UnionType):
        return tuple(argument for argument in get_args(hint) if argument is not type(None))
    return (hint,)


def _annotated_block(cls: type, key: str, source: str | Path, where: str) -> type:
    """Returns the one block class a field's annotation names, for a field whose class declares `None`.

    The declared value states nothing here, so the annotation is what says which block a mapping is. Two block classes
    in one annotation is a question a file cannot answer - a mapping does not say which of them it builds - so it is
    refused by name rather than guessed.

    Raises:
        ConfigFileError: If the annotation names no block class, or more than one.
    """
    hint = _hint(cls, key)
    classes = [member for member in _members(hint) if _is_config_class(member)]
    if len(classes) == 1:
        return classes[0]
    if classes:
        raise ConfigFileError(
            source,
            where,
            f"is set from a mapping, and its annotation ({_name(hint)}) names {len(classes)} block classes "
            f"({', '.join(cls_.__name__ for cls_ in classes)}), so which one a mapping builds is not stated; state the "
            "block in the config class",
        )
    raise ConfigFileError(
        source,
        where,
        f"is set from a mapping, and {where} declares no value here to type it against and its annotation "
        f"({_name(hint)}) names no block class; a structured value belongs in the config class",
    )


def _annotated_value(cls: type, key: str, value: Any, source: str | Path, where: str) -> Any:
    """Returns a setting typed against the annotation of a field whose class declares `None`, or :data:`_UNKNOWN`.

    The **value's own shape** picks the member: a flag fits a ``bool``, a number a ``float`` (or an ``int``), a string a
    ``str``, and a sequence a ``tuple``/``list``. A field whose annotation names only blocks has no member a scalar fits,
    which is what makes ``vase: 3`` a setting that fails here rather than an integer the scene meets later.

    :data:`_UNKNOWN` is returned only where the annotation resolves to nothing at all — ``object | None``, a class this
    cannot import — because there is then nothing to check against and the caller's untyped reading stands.

    Raises:
        ConfigFileError: If no member fits the value, or more than one does.
    """
    hint = _hint(cls, key)
    members = _members(hint)
    fitting = [member for member in members if _fits(member, value)]
    if len(fitting) == 1:
        return _convert(value, _sample(fitting[0]), source, where)
    if not any(_typeable(member) for member in members):
        # Nothing in the annotation is a type this can check against - `object`, a `dict[str, Any]`, an upstream class
        # this cannot import - so there is no statement to hold the value to and the untyped reading stands.
        return _UNKNOWN
    if not fitting:
        raise ConfigFileError(
            source,
            where,
            f"is {_kind(value)}, and {where} declares no value here to type it against and its annotation "
            f"({_name(hint)}) has no member that fits {_kind(value)}; it is stated in the config class",
        )
    raise ConfigFileError(
        source,
        where,
        f"is {_kind(value)}, and {where}'s annotation ({_name(hint)}) has {len(fitting)} members that fit "
        f"{_kind(value)}, so which one this setting is is not stated",
    )


def _typeable(member: Any) -> bool:
    """Whether one annotation member is a type a file's value can be checked
    against [-]: the four scalars, a sequence of values, a mapping whose
    contents a later layer validates, or a block class.
    """
    if member is bool or member is int or member is float or member is str:
        return True
    origin = get_origin(member)
    return origin in (tuple, list, MappingABC) or _is_config_class(member)


def _fits(member: Any, value: Any) -> bool:
    """Whether a value's own shape fits one annotation member [-]: how a union knows which half a file meant.

    A ``bool`` is not a number here even though Python says it is one, because a file that writes ``true`` means the
    flag and not the integer; and a sequence holding a mapping fits nothing, because that is a list of blocks, which is
    a statement this cannot type.
    """
    if member is bool:
        return isinstance(value, bool)
    if member is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if member is float:
        # YAML has one number type, so an integer where a float is annotated is the same setting written differently.
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if member is str:
        return isinstance(value, str)
    if get_origin(member) is MappingABC:
        return isinstance(value, Mapping)
    if get_origin(member) in (tuple, list):
        return isinstance(value, (list, tuple)) and not any(isinstance(item, Mapping) for item in value)
    return False


def _merge(declared: Any, value: Mapping[str, Any], source: str | Path, where: str) -> Any:
    """Sets the named fields of a declared block, on a copy, and returns it.

    A ``@configclass`` instance is mutable, so it is set in place — that is what the task tier's files have always done,
    and it keeps the block's derived values. One of this repository's own statements is a **frozen** dataclass
    (:class:`policy.act.ACTConfig`, :class:`policy.encoders.EncoderCfg`), which cannot be set at all, so it is rebuilt
    with :func:`dataclasses.replace`: the same fields, the class's own ``__post_init__`` run again, and a new object
    either way.
    """
    owner = type(declared)
    changes = {
        key: _settle(owner, key, _member(declared, key, source, f"{where}.{key}"), item, source, f"{where}.{key}")
        for key, item in value.items()
    }
    if _frozen(declared):
        return dataclasses.replace(declared, **changes)
    for key, item in changes.items():
        setattr(declared, key, item)
    return declared


def _blocks(cls: type, key: str, value: Any, source: str | Path, where: str) -> tuple:
    """Builds one block per entry of a list, typed against the block class the field's own annotation names.

    The declared value is an empty tuple and carries no element class, so the annotation is the only thing that says
    which fields each entry has. It is resolved through :func:`_element_class`, and a field whose annotation cannot be
    resolved is refused the way a list of blocks always was — a file cannot be handed a block class it did not name.

    Raises:
        ConfigFileError: If the field's element class cannot be resolved, an entry names an unknown field or a value its
            class refuses.
    """
    element = _element_class(cls, key)
    if element is None:
        raise ConfigFileError(
            source, where, f"holds a mapping, and {where} is a list of values; a list of blocks belongs in the config "
            "class"
        )
    blocks = []
    for index, item in enumerate(value):
        inner = f"{where}[{index}]"
        missing = sorted(name for name in _required(element) if name not in item)
        if missing:
            # An entry *is* a block, so it states every field the block has no default for. Said here rather than by
            # the constructor's own `TypeError`, which would name a positional argument instead of the file's setting.
            raise ConfigFileError(
                source, inner, f"states no {', '.join(missing)}; a {element.__name__} entry is a whole block, and "
                f"{'those fields have' if len(missing) > 1 else 'that field has'} no default"
            )
        kwargs = {
            name: _settle(
                element, name, _entry_declared(element, name, source, f"{inner}.{name}"), setting, source,
                f"{inner}.{name}",
            )
            for name, setting in item.items()
        }
        try:
            blocks.append(element(**kwargs))
        except (ValueError, TypeError) as exc:
            raise ConfigFileError(source, inner, f"is refused by {element.__name__}: {exc}") from None
    return tuple(blocks)


def _entry_declared(element: type, name: str, source: str | Path, where: str) -> Any:
    """Returns what one field of a *block entry* is typed against.

    An entry is a whole block rather than a set of overrides, so it states every field its class has no default for —
    ``policy.encoders.EncoderCfg.source`` is one. There is no declared value to type such a field against, and an
    untyped setting is a hole a misspelling falls through, so the field's own **annotation** is read instead
    (:func:`_sample` turns a type into the one value that stands for it).
    """
    field = getattr(element, "__dataclass_fields__", {}).get(name)
    if field is None:
        raise ConfigFileError(source, where, f"is not a setting of {element.__name__}; it has {_names(element)}")
    if field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING:
        return _declared(element, name, source, where)
    return _sample(_hint(element, name))


def _required(element: type) -> tuple[str, ...]:
    """Returns the field names a block entry has to state [-]: the ones its class declares no value for."""
    return tuple(
        name
        for name, field in getattr(element, "__dataclass_fields__", {}).items()
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    )


def _hint(cls: type, name: str) -> Any:
    """Returns one field's annotation, resolved, or ``None`` when no class of the MRO can resolve it.

    Asked of every class in the MRO rather than of `cls` alone, because the annotations that fail to resolve are often
    the *subclass's* and the field is a parent's. ``@configclass`` copies a parent's annotations into the subclass that
    inherits them, so the shared scene kit's `robot: Any` is also an annotation *of* each family's scene class — resolved
    in that family's module, where `Any` is not imported — and asking `cls` alone would cost a file the type of every
    field that class inherited. The first class that resolves and has the name answers.
    """
    for base in cls.__mro__:
        try:
            resolved = get_type_hints(base)
        except Exception:  # noqa: BLE001 - a class whose annotations do not resolve answers nothing
            continue
        if name in resolved:
            return resolved[name]
    return None


def _sample(hint: Any) -> Any:
    """Returns a value that stands for a type, so a field with no declared default is still typed against something.

    The declared *value* is normally the type source; where there is none, this is the same information read off the
    annotation. It covers the four scalars and the two sequences a block's required fields are written as (``str``,
    ``int``, ``float``, ``bool``, and ``tuple``/``list``), and answers ``None`` for anything else — including a
    required *block* — which leaves the value as the file wrote it rather than guessing.
    """
    if hint is None:
        return None
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        # `str | None` is a string that may be absent, and the absent half says nothing about the present one.
        inner = [argument for argument in get_args(hint) if argument is not type(None)]
        return _sample(inner[0]) if len(inner) == 1 else None
    if hint is bool:
        return False
    if hint is int:
        return 0
    if hint is float:
        return 0.0
    if hint is str:
        return ""
    if origin is tuple:
        return ()
    if origin is list:
        return []
    return None


def _element_class(cls: type, key: str) -> type | None:
    """Returns the block class a field annotated ``tuple[SomeCfg, ...]`` holds, or ``None``.

    ``None`` is not "no blocks": it is "this field's element class is not something a file can be typed against", which
    is every field that is not a tuple of exactly one dataclass — a tuple of strings, or an upstream class whose
    annotation resolves to nothing importable from its own module. The caller refuses the value in that case.
    """
    arguments = get_args(_hint(cls, key))
    element = arguments[0] if arguments else None
    return element if isinstance(element, type) and _is_config_class(element) else None


def _convert(value: Any, declared: Any, source: str | Path, where: str) -> Any:
    """Returns one setting's value, typed against the value the class declares for it.

    The declared *value* is the type source, not the annotation: ``@configclass`` annotations are strings under
    ``from __future__ import annotations``, while the value is the object the class actually ships — which is also what
    makes an ``object``-annotated field (every MDP term) work.
    """
    if value is None:
        if declared is None:
            return None
        raise ConfigFileError(
            source, where, f"is null, and {where} declares {_kind(declared)}; leave the key out instead"
        )
    if callable(declared) and not _is_config(declared):
        raise ConfigFileError(
            source, where, "is a function (an MDP term or a class), and a file sets settings, not code"
        )
    if isinstance(declared, bool):
        if not isinstance(value, bool):
            raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is a flag (true or false)")
        return value
    if isinstance(declared, float):
        # YAML has one number type: an integer where a float is declared is the same setting written differently.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is a number")
        return float(value)
    if isinstance(declared, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is a whole number")
        return int(value)
    if isinstance(declared, str):
        if not isinstance(value, str):
            raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is a string")
        return value
    if isinstance(declared, (tuple, list)):
        if not isinstance(value, (list, tuple)):
            raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is a list")
        if any(isinstance(item, Mapping) for item in value):
            raise ConfigFileError(
                source, where, f"holds a mapping, and {where} is a list of values; a list of blocks belongs in the "
                f"config class"
            )
        return tuple(value) if isinstance(declared, tuple) else list(value)
    if declared is None:
        return copy.deepcopy(value)
    raise ConfigFileError(source, where, f"is {_kind(value)}, and {where} is {_kind(declared)}")


def _frozen(value: Any) -> bool:
    """Returns whether a dataclass instance belongs to a class that cannot be set field by field."""
    return bool(getattr(getattr(type(value), "__dataclass_params__", None), "frozen", False))
