"""The one thing `tools/deps.py` has to do that no other tool does: run before its own dependencies are installed.

This is the checker, so on a machine that has nothing it is the first thing a person runs — and measured, it was not
capable of it. `tools/deps.py` imported `visualization.viewer` at module scope, `visualization` imports numpy and Pillow
on the way in (`visualization.reproject`, `visualization.software`) and torch behind them (`hardware.kinematics`), so the
tool that installs the dependencies died on the first one: `No module named 'numpy'`, and with numpy and Pillow added,
`No module named 'torch'`.

The stack is *blocked* rather than uninstalled in the test below, so the test says the same thing on a box that has it.
The two names the tool needed are read lazily, and the fallback for each is pinned to the thing it stands in for.
"""

from __future__ import annotations

import subprocess
import sys

#: What the tool may not import, and the stack those names lead to when the checker runs before it is installed.
_BLOCKED = ("numpy", "torch", "PIL", "visualization", "hardware")

_IMPORT_PROBE = """
import importlib.abc, sys


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ImportError("blocked: " + name)
        return None


sys.meta_path.insert(0, Block())
sys.path.insert(0, {root!r})
import tools.deps as tool

tool.parser()
tool.utf8_streams()
print("view", ",".join(tool.viewer_types()))
"""


def test_importing_the_tool_does_not_import_the_stack() -> None:
    """The checker is the one entry point that must run where the stack is not installed, so it may pull in none of it.

    Measured on a fresh environment: `python tools/deps.py` died with `No module named 'numpy'` — the tool that installs
    the dependencies imported them first — and with numpy and Pillow added, on `torch`. Blocking the stack is how this
    test says the same thing on a box that has it.
    """
    from assets.cache import REPO_ROOT

    script = _IMPORT_PROBE.format(blocked=_BLOCKED, root=str(REPO_ROOT))
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert "view newton,rerun,viser" in completed.stdout, (
        "the fallback is what answers on a machine with no stack, and it still names every viewer"
    )


def test_the_tools_fallback_viewer_names_are_the_stacks_own() -> None:
    """The one constant this tool repeats, pinned to the thing it repeats so the two cannot drift apart in silence."""
    from tools.deps import _FALLBACK_VIEWER_TYPES, viewer_types
    from visualization.viewer import VIEWER_TYPES

    assert _FALLBACK_VIEWER_TYPES == VIEWER_TYPES
    assert viewer_types() == VIEWER_TYPES, "and the accessor reads the stack whenever the stack is importable"
