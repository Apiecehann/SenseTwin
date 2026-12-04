"""Shape-specific contact materials for migrated tasks (docs/02-tasks §14.6)."""

from fnmatch import fnmatchcase

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder


def apply_materials(builder, overrides):
    """Apply explicit shape patterns after body-wide defaults; refuse unmatched patterns."""
    arrays = {
        "ke": "shape_material_ke",
        "kd": "shape_material_kd",
        "mu": "shape_material_mu",
        "mu_torsional": "shape_material_mu_torsional",
        "mu_rolling": "shape_material_mu_rolling",
    }
    custom = {"condim": "mujoco:condim", "priority": "mujoco:geom_priority"}
    for pattern, values in overrides.items():
        indices = [
            i
            for i, label in enumerate(builder.shape_label)
            if fnmatchcase(label, pattern)
        ]
        if not indices:
            raise ValueError(f"contact material pattern matches no shape: {pattern}")
        for key, value in values.items():
            if key in arrays:
                if value < 0 or (key == "ke" and value == 0):
                    raise ValueError(f"invalid contact {key}: {value}")
                array = getattr(builder, arrays[key])
                for i in indices:
                    array[i] = float(value)
            elif key == "point_contact":
                if not isinstance(value, bool):
                    raise ValueError(f"point_contact must be a boolean: {value!r}")
                if value:
                    flag = int(resolve_symbol("ShapeFlags")[0].HYDROELASTIC)
                    for i in indices:
                        builder.shape_flags[i] &= ~flag
            elif key in custom:
                if key == "condim" and value not in (1, 3, 4, 6):
                    raise ValueError(f"invalid contact dimension: {value}")
                attr = builder.custom_attributes[custom[key]]
                if attr.values is None:
                    attr.values = {}
                for i in indices:
                    attr.values[i] = int(value)
            else:
                raise ValueError(f"unknown contact material field: {key}")


def bind_materials(overrides):
    manager = resolve_symbol("NewtonManager")[0]
    event = resolve_symbol("PhysicsEvent")[0]
    handles = []

    def once(payload=None):
        handles[0].deregister()
        apply_materials(current_builder(), overrides)

    handles.append(manager.register_callback(once, event=event.MODEL_INIT))
    return handles[0]
