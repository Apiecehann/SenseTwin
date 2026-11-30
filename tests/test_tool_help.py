"""Every tool answers ``--help``, and the answer names what the tool takes.

`AGENTS.md` states the rule — a tool shows its usage and every parameter, so a user does not have to read its source to
call it — and this is the scan that holds it. What counts as a tool is a file in `tools/` that runs something when it is
executed: the `if __name__ == "__main__"` block. The one shared vocabulary, `tools/lens_options.py`, is imported *by*
tools and has no such block, so it is correctly not in this scan.

**Why the tool is called and not spawned.** `--help` is answered by argparse before any work, so the call is
in-process: the same argument list a console would pass, the same exit code, and no second interpreter paying a torch
import per tool. The one thing this cannot see is a tool whose console entry point is wrong, which is what
`tools/<tool>.py --help` in a terminal is for.

`tools/asset_closure.py` is the case that made the rule worth a scan: it read `--help` as an unknown positional, found
no set names in it, and ran the *whole closure check* — exit 0, no usage, and a user asking "what does this take?"
received a USD dependency report instead.
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"

MAIN_GUARD = 'if __name__ == "__main__":'
"""The block that makes a file in `tools/` a tool rather than a module the tools share."""

FRAMEWORK = re.compile(
    r"^\s*(?:from|import) "
    r"(?:assets|control|deps|export|hardware|logger|policy|recording|runtime|tasks|visualization)\b",
    re.MULTILINE,
)
"""An import of a module of this framework, at any indentation: the tools that need one import it inside a function."""

PRELUDE = "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))"
"""The one line that puts the repository root ahead of the tool's own directory on `sys.path`."""


def _tools() -> list[str]:
    """Returns the name of every tool, sorted, taken from the files that run when executed."""
    return [
        path.stem
        for path in sorted(TOOLS.glob("*.py"))
        if MAIN_GUARD in path.read_text(encoding="utf-8")
    ]


def test_the_scan_reads_the_tools() -> None:
    """A scan that found no tools would pass, so its input is asserted rather than assumed."""
    found = _tools()
    assert len(found) > 15, f"the scan found only {len(found)} tools, so it is not reading tools/"
    assert "flags" not in found and "lens_options" not in found, "a shared vocabulary is not a tool"


@pytest.mark.parametrize("name", _tools())
def test_a_tool_that_imports_the_framework_puts_the_root_on_the_path(name: str) -> None:
    """`python tools/<tool>.py` puts `tools/` first on `sys.path`, where `tools/deps.py` shadows the `deps` package.

    Three tools imported the framework only inside the function that needed it and never put the repository root ahead
    of their own directory, so `python tools/diag_cup.py` died on ``No module named 'deps.checks'; 'deps' is not a
    package`` while every test passed — a test imports the tool with the root already on the path. The fix is the
    preamble the other tools carry, and this is the check that it is there.
    """
    source = (TOOLS / f"{name}.py").read_text(encoding="utf-8")
    if not FRAMEWORK.search(source):
        pytest.skip(f"tools/{name}.py imports no framework module")
    assert PRELUDE in source, (
        f"tools/{name}.py imports the framework but does not put the repository root ahead of `tools/` on `sys.path`, "
        f"so `python tools/{name}.py` would import `tools/deps.py` instead of the `deps` package"
    )


@pytest.mark.parametrize("name", _tools())
def test_a_tool_answers_help_and_exits_zero(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--help` prints a usage line and the help flag itself, and exits 0 without doing the tool's work."""
    module = importlib.import_module(f"tools.{name}")
    takes_argv = "argv" in inspect.signature(module.main).parameters
    monkeypatch.setattr(sys, "argv", [f"tools/{name}.py", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        if takes_argv:
            module.main(["--help"])
        else:
            module.main()
    assert exit_info.value.code == 0, f"tools/{name}.py --help exited {exit_info.value.code}"
    printed = capsys.readouterr().out
    assert "usage:" in printed, f"tools/{name}.py --help printed no usage line"
    assert "-h, --help" in printed, f"tools/{name}.py --help does not name the help flag, so it is not argparse's help"
