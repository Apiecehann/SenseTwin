"""Runtime joint drives from authored scene joints."""
from __future__ import annotations

import re

from .numbers import _is_finite_number


def runtime_joint_drives(body, measured_names=()):
    """Resolve the effective PD coefficients against named articulation joints."""
    names = set(measured_names) | {name for name in body.get("init_state", {}).get("joint_pos", {})
                                   if re.fullmatch(r"[\w:-]+", name)}
    drives = {}
    for actuator in body.get("actuators", {}).values():
        for name in names:
            if not any(re.fullmatch(expr, name) for expr in actuator.get("joint_names_expr", ())):
                continue
            values = []
            for key in ("stiffness", "damping"):
                value = actuator.get(key)
                if isinstance(value, dict):
                    value = next((v for expr, v in value.items() if re.fullmatch(expr, name)), None)
                values.append(value if _is_finite_number(value) and value >= 0 else None)
            drives[name] = tuple(values)
    return drives
