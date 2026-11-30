"""No two modules under `tests/` share a basename, because pytest imports a test module by its basename.

`pytest.ini` runs with `--dist loadscope` and there is no `__init__.py` under `tests/`, so pytest puts each test file's
own directory on `sys.path` and imports the file by its own name. Two modules with one name are therefore one module:
the second one collected fails with ``import file mismatch`` rather than a case failing, and a helper imported as a bare
name (`from _gel_scene import ...`) resolves to whichever copy reached `sys.modules` first. A split that names a new file
after a subject another directory already has is exactly what this catches — measured, `tests/hardware/test_camera_frames.py`
beside `tests/deps/test_camera_frames.py` took the whole suite down to an error after 17 minutes.

`conftest.py` is deliberately not covered: pytest gives each directory's own conftest its own identity, which is what
lets `tests/hardware/conftest.py` hold the gel fixtures without colliding with any other directory's.
"""

from __future__ import annotations

import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODULES = sorted(path for path in (ROOT / "tests").rglob("*.py") if path.name != "conftest.py")
"""Every module under `tests/` that pytest or a bare import has to tell apart by name."""


def test_the_scan_reads_the_suite() -> None:
    """A scan that reads nothing passes for the wrong reason, so this half is earned."""
    assert len(MODULES) > 150, "this suite is a couple of hundred modules, not a handful"


def test_no_two_modules_under_tests_share_a_basename() -> None:
    """A duplicate name is one importable module, so the second copy either errors or is never the one imported."""
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for path in MODULES:
        seen[path.name].append(path.relative_to(ROOT).as_posix())
    duplicates = {name: paths for name, paths in seen.items() if len(paths) > 1}
    assert not duplicates, (
        "these modules share a basename, and pytest imports a module under `tests/` by its basename, so one of them is "
        "never the one that runs:\n  "
        + "\n  ".join(f"{name}: {', '.join(paths)}" for name, paths in sorted(duplicates.items()))
    )
