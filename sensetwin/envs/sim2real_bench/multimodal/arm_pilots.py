"""Explicit single-case arm pilots. The current task defaults remain unchanged."""

from importlib import import_module

TOOLS = {"O02": "dimm", "T02": "pdu", "T03": "wipe"}
PILOTS = {code: "fr3-" + tool for code, tool in TOOLS.items()}


def protocol(code, pilot):
    if code not in PILOTS or PILOTS[code] != pilot:
        raise ValueError("Unknown whole-arm pilot")
    return import_module(f".{TOOLS[code]}_data", __package__)


def sample_contacts(rows, ticks, loads):
    import numpy as np

    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or (rows[:, :2] % 1).any()
        or not np.isin(rows[:, 1], [0, 1]).all()
        or np.any(rows[:, 4] <= 0)
        or rows[0, 0] < 0
        or rows[-1, 0] >= len(loads)
        or (np.diff(rows[:, 0]) < 0).any()
    ):
        raise ValueError("Invalid FR3 pad contacts")
    force = np.zeros((len(loads), 2))
    np.add.at(force, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    if not np.allclose(force, loads[:, :2], rtol=0, atol=1e-9):
        raise ValueError("FR3 pad loads differ from scored contacts")
    selected = rows[np.isin(rows[:, 0], ticks[1:-1] - 1)].copy()
    selected[:, 0] = np.searchsorted(ticks, selected[:, 0] + 1)
    return selected
