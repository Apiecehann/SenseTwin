"""What every move-cup spec case starts from: the repository root, the shipped sheet, and its camera entries.

`tests/tasks/test_move_cup_spec.py` and the camera file beside it are one subject split across files, so the sheet a
case reads and the pair of mounts it states live here rather than being restated in each: the tier carries no camera,
and the two measured mounts are the sheet's own (`docs/04-hardware` §13.1). This is the `_config_file_scene.py`
shape — values a test file's cases would otherwise restate — and not a conftest, because nothing here is a fixture.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = REPO_ROOT / "examples" / "configs" / "move-cup.yml"


def _entries():
    """Returns the shipped sheet's camera entries, in panel order — ``(wrist, scene)``.

    The tier carries no camera, so the two measured mounts live in ``examples/configs/move-cup.yml`` and nowhere else
    (`docs/04-hardware` §13.1). A case that needs one of them, or the pair with one field changed, reads it there and
    replaces the field: nothing is inherited, so there is no second copy of a mount to keep in step.
    """
    from tasks.config_file import load_task_config

    return load_task_config(SHEET).sensors.camera_entries()
