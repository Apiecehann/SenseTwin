"""No test *module* skips on a package a rendering path installs, because the file's other tests would go with it.

A rendering path is a choice a machine makes rather than a fact about the stack (`docs/01-dependencies` §11), so a test
file that opens with ``pytest.importorskip("isaaclab_ov")`` disappears whole on a machine that chose neither path —
taking with it the tests in that file which need no wheel at all: the registry's names, the placeholder's refusal, the
data-type refusals, and the path a task's renderer names. Those are exactly the facts a Warp-only machine has to get
right, and they were once lost this way: both files that name the RTX backend skipped wholesale and nothing failed,
because the box this suite runs on has the wheel (`tests/hardware/test_renderers.py`,
`tests/tasks/test_renderer_config.py`).

So the rule is about *where* the skip is, not whether there is one. A test that builds an optional backend asks for the
wheel inside itself, at the point of use, and the rest of the file still runs:

    def test_the_rtx_backend_is_the_class_this_tier_supplies() -> None:
        pytest.importorskip("isaaclab_ov")
        ...

The packages come from the declaration — every import name of every pin of every declared path — so a third rendering
path is covered the day it is declared, while the stack's own ``warp`` and ``isaaclab`` are deliberately not in that
set: a box without those cannot run this framework at all, and ``test_every_import_name_resolves`` in
``tests/deps/test_pins.py`` is the test that says so.
"""

from __future__ import annotations

import ast
from pathlib import Path

from deps.pins import declared_paths, pins_of_path

ROOT = Path(__file__).resolve().parents[1]

OPTIONAL_IMPORTS = frozenset(
    name for path in declared_paths() for pin in pins_of_path(path) for name in pin.imports
)
"""Every import name the pins of an optional rendering path carry, e.g. ``isaaclab_ov``, ``isaacsim``, ``ovrtx``."""

WHOLE_FILE_IS_THE_SUBJECT = {
    "tests/deps/test_ovrtx_backend.py": "every test in it is about that backend's fan-out",
    "tests/deps/test_ovrtx_context.py": "every test in it is about how that backend routes one camera's calls",
    "tests/deps/test_ovrtx_stage.py": "every test in it is about the product text its one stage is loaded with",
    "tests/deps/test_ovrtx_step.py": "every test in it is about the bounded step this tier answers itself",
    "tests/deps/test_ovrtx_device_guard.py": "every test in it drives the window that backend takes on the device",
    "tests/integration/test_ovrtx_tiling.py": "every test in it renders through that backend's tiled product",
}
"""Files whose every test needs the wheel, so a whole-file skip measures what a per-test one would.

Adding an entry is a decision rather than a formality: the file has to be *about* the backend, with no test in it that
could run without the wheel, which is what makes the wholesale skip honest there and dishonest everywhere else. The
split of that backend's one test file into four is what the three middle entries are: each holds only tests that need the
wheel, because the exempt file held only those. The
files that measure *both* backends are not on this list for exactly that reason: the tracer's own tests in
``tests/integration/test_renderer_backends.py`` run wherever the scene does, and the four that need the wheel ask for it
themselves.
"""


def _is_importorskip(call: ast.Call) -> bool:
    """Returns whether a call is ``pytest.importorskip(...)`` or a bare ``importorskip(...)``."""
    if isinstance(call.func, ast.Attribute):
        return call.func.attr == "importorskip"
    return isinstance(call.func, ast.Name) and call.func.id == "importorskip"


def _package(call: ast.Call) -> str:
    """Returns the package a call names, or empty when it does not name one as a literal."""
    if not call.args:
        return ""
    first = call.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""


def module_level_skips(tree: ast.Module) -> list[str]:
    """Returns the optional packages a module skips on before any test inside it has run.

    A call in a function body is *not* one of these: that is the fix, and it is what makes the two shapes different
    rather than a matter of taste. A class body's call is, because a class body runs at import time like the module's
    own statements do.
    """
    found: list[str] = []

    def visit(node: ast.AST, deferred: bool) -> None:
        for child in ast.iter_child_nodes(node):
            body = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if not deferred and isinstance(child, (ast.Assign, ast.AnnAssign, ast.Expr)):
                value = child.value
                if isinstance(value, ast.Call) and _is_importorskip(value):
                    package = _package(value)
                    if package in OPTIONAL_IMPORTS:
                        found.append(package)
            visit(child, deferred or body)

    visit(tree, False)
    return found


def test_no_test_module_skips_on_a_rendering_paths_package() -> None:
    """A file may skip a test on an optional path's wheel; it may not skip itself on one."""
    offenders: list[str] = []
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative in WHOLE_FILE_IS_THE_SUBJECT:
            continue
        for package in module_level_skips(ast.parse(path.read_text(encoding="utf-8"))):
            offenders.append(f"{relative} skips the whole module on {package!r}")
    assert not offenders, (
        "these files would vanish on a machine that never installed that rendering path, and their other tests with "
        "them; ask for the wheel inside the test that needs it instead (`docs/01-dependencies` §11):\n  "
        + "\n  ".join(offenders)
    )


def test_the_scan_reads_the_declaration_and_the_suite() -> None:
    """A scan that reads nothing passes for the wrong reason, so both halves are earned here.

    ``isaacsim`` is deliberately absent from the set and that is a fact about the declaration rather than a gap: an
    application pin carries no import names, because the app's own interpreter is the only place its package imports
    from (``deps.pins.Pin.app``). What guards *that* backend is not an ``importorskip`` at all but
    :func:`deps.app.app_running`, which every ``isaac_rtx`` test in the suite asks inside the test it belongs to.
    """
    assert {"isaaclab_ov", "ovrtx"} <= OPTIONAL_IMPORTS, "the import names the declared paths carry"
    assert "isaacsim" not in OPTIONAL_IMPORTS, "the app is proved by its release directory, not by an import"
    assert len(list((ROOT / "tests").rglob("test_*.py"))) > 90, "this suite is a hundred-odd files, not a handful"
    for relative, why in WHOLE_FILE_IS_THE_SUBJECT.items():
        assert (ROOT / relative).is_file(), f"{relative} is excepted because {why}, so a stale entry is a wrong claim"
    assert module_level_skips(ast.parse('pytest.importorskip("isaaclab_ov")\n')) == ["isaaclab_ov"]
    assert module_level_skips(ast.parse('wheel = pytest.importorskip("isaaclab_ov")\n')) == ["isaaclab_ov"], (
        "the shape every RTX test file in this repository used to open with, bound to a name rather than bare"
    )
    assert module_level_skips(ast.parse('def test_x():\n    pytest.importorskip("isaaclab_ov")\n')) == [], (
        "while the point-of-use skip — the fix — is not what this scan is looking for"
    )
    assert module_level_skips(ast.parse('pytest.importorskip("warp")\n')) == [], (
        "and the stack's own wheels are not a rendering path: a box without them cannot run this framework at all"
    )
