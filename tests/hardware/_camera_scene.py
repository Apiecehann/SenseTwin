"""The sheet the camera cases read, and the mounts it states: the one home of every camera number asserted here.

`tests/hardware/test_camera_tier.py` and the files beside it each pin a different half of the camera tier — what a
mount is and what it frames, the lens a run states, the entries a run carries, and the frame a reader gets — so the
sheet they all read and the mounts it resolves to live here rather than being restated in each. The files beside
*tests/hardware/test_camera_tier.py* read the same sheet for their own subject and state it themselves.
"""

from __future__ import annotations

from pathlib import Path

from tasks.config_file import load_task_config


SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both mounts: the one home of every number asserted below."""

_CFG = load_task_config(SHEET)
WRIST_ENTRY = _CFG.sensors.entry("wrist")
"""The shipped wrist entry — a :class:`~hardware.sensors.kinds.SensorCfg`, whole: bind, placement, lens."""
SCENE_ENTRY = _CFG.sensors.entry("scene")
"""The shipped scene entry, the same way."""

SHIPPED = _CFG.sensors.resolved_mounts()
"""The two mounts the sheet states, resolved in panel order — what :func:`camera_mounts` makes of its entries."""
_BY_NAME = {mount.name: mount for mount in SHIPPED}
WRIST_CAMERA = _BY_NAME["wrist"]
SCENE_CAMERA = _BY_NAME["scene"]
