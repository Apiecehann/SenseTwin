"""Explicit single-case arm pilots. The current task defaults remain unchanged."""

from importlib import import_module

TOOLS = {
    "O02": "dimm",
    "T02": "pdu",
    "T03": "wipe",
    "A03": "can",
    "A01": "pour",
    "A02": "bead",
    "A04": "press",
    "O01": "driver",
    "O05": "cell",
    "A05": "peg",
}
PILOTS = {
    code: (
        "piper-" if code in ("O05", "A05") else "panda-" if code in ("A01", "A02", "A03", "A04", "O01") else "fr3-"
    )
    + tool
    for code, tool in TOOLS.items()
}


def protocol(code, pilot):
    if code not in PILOTS or PILOTS[code] != pilot:
        raise ValueError("Unknown whole-arm pilot")
    module = "bead_arm_data" if code == "A02" else TOOLS[code] + "_data"
    return import_module("." + module, __package__)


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
        raise ValueError("Invalid arm pad contacts")
    force = np.zeros((len(loads), 2))
    np.add.at(force, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    if not np.allclose(force, loads[:, :2], rtol=0, atol=1e-9):
        raise ValueError("Arm pad loads differ from scored contacts")
    selected = rows[np.isin(rows[:, 0], ticks[1:-1] - 1)].copy()
    selected[:, 0] = np.searchsorted(ticks, selected[:, 0] + 1)
    return selected


# Sealed case-0 trajectories generated at a10ba42 or earlier. The camera update
# affects only rendering. Accept a prior worker only for its exact metrics AND
# raw trajectory. Both files are hashed independently in each protocol.
SEALED = {
    "fr3-dimm": (
        "54fc3c578f1e765f5e6fd3e9b2706da2ca00e771db4a4f870ffba750148fe9f4",
        "ae8646935f65737e1a7ee263a5f9a3b1a619925e50876b65c7cfd95d2e451bc9",
        "32d69e788fbcf871e6b60d8795ea07c44f684badca58b39f4290d8ddc1e5045d",
    ),
    "fr3-pdu": (
        "1e89bbdc516f31e97fb87ca71427e95a667151947a60788748bc1a532a170aef",
        "ced4db8af7cb6acfc1a59081e7a08550ac187839820a17973fa6574bedc305db",
        "195e71a023508bf9908f898df73c5e42e8d4c2cedde7220ac42d590b29975b67",
    ),
    "fr3-wipe": (
        "8d25c90223dbed2a4ca73b991fdd016c9b0627bee2f473024b239e150edb2c8b",
        "dca2a3093f1d9fc8b08590522eb25268c41287ec7dd66f15fe28d5b1743ef024",
        "d1bfbf483468a7c63d0736f5388991bd559cae87b4c5bac22e506e1986583d4f",
    ),
}


def verified_worker(record, producer, worker_digest):
    return producer == worker_digest or (
        record["case"] == 0
        and SEALED.get(record["arm_pilot"])
        == (producer, record["metrics_sha256"], record["trajectory_sha256"])
    )
