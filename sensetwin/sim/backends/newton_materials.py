"""Apply per-shape contact materials before Newton model finalization."""

from fnmatch import fnmatchcase
from math import isfinite

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder


_MATERIALS = {"ke", "kd", "kf", "mu", "mu_torsional", "mu_rolling"}
_CUSTOM = {"condim": "mujoco:condim", "priority": "mujoco:geom_priority"}


def _matches(builder, pattern):
    indices = [
        i
        for i, label in enumerate(builder.shape_label)
        if fnmatchcase(label, pattern)
    ]
    if not indices:
        message = f"contact material pattern matches no shape: {pattern}"
        raise ValueError(message)
    return indices


def _material_value(key, value):
    if key == "kf" and not isfinite(value):
        raise ValueError(f"invalid contact {key}: {value}")
    if value < 0 or (key == "ke" and value == 0):
        raise ValueError(f"invalid contact {key}: {value}")
    return float(value)


def _validate_custom(key, value):
    if key not in _CUSTOM:
        raise ValueError(f"unknown contact material field: {key}")
    if key == "condim" and value not in (1, 3, 4, 6):
        raise ValueError(f"invalid contact dimension: {value}")


def _apply_custom(builder, indices, key, value):
    _validate_custom(key, value)
    attr = builder.custom_attributes[_CUSTOM[key]]
    if attr.values is None:
        attr.values = {}
    _assign(attr.values, indices, int(value))


def _point_contact(builder, indices, value):
    if not isinstance(value, bool):
        raise ValueError(f"point_contact must be a boolean: {value!r}")
    if value:
        _disable_hydroelastic(builder, indices)


def _disable_hydroelastic(builder, indices):
    flag = int(resolve_symbol("ShapeFlags")[0].HYDROELASTIC)
    for i in indices:
        builder.shape_flags[i] &= ~flag


def _assign(array, indices, value):
    for i in indices:
        array[i] = value


def _apply_field(builder, indices, key, value):
    if key == "point_contact":
        return _point_contact(builder, indices, value)
    if key in _MATERIALS:
        number = _material_value(key, value)
        array = getattr(builder, f"shape_material_{key}")
        return _assign(array, indices, number)
    _apply_custom(builder, indices, key, value)


def apply_materials(builder, overrides):
    """Apply shape overrides after body defaults, requiring a match."""
    for pattern, values in overrides.items():
        indices = _matches(builder, pattern)
        for key, value in values.items():
            _apply_field(builder, indices, key, value)


def bind_materials(overrides):
    manager = resolve_symbol("NewtonManager")[0]
    event = resolve_symbol("PhysicsEvent")[0]
    handles = []

    def once(payload=None):
        handles[0].deregister()
        apply_materials(current_builder(), overrides)

    handles.append(manager.register_callback(once, event=event.MODEL_INIT))
    return handles[0]
