"""Python concurrency is confined to approved compile/channel boundaries."""
import ast
from pathlib import Path

import sensetwin.sensors.audio.pbr_engine as engine


ROOT = Path(engine.__file__).resolve().parent
PREPARATION = "preparation/pool.py"
CHANNEL_DISPATCH = "render/channel_dispatch.py"
ALLOWED = frozenset({PREPARATION, CHANNEL_DISPATCH})


def _concurrent_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"ThreadPoolExecutor", "ProcessPoolExecutor", "Pool"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "concurrent.futures" and any(
                    alias.name in names for alias in node.names):
                found.append(node.lineno)
        if isinstance(node, ast.Import):
            if any(alias.name == "multiprocessing" for alias in node.names):
                found.append(node.lineno)
    return found


def test_thread_pool_executor_exists_only_in_approved_modules():
    offenders = {}
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        lines = _concurrent_imports(path)
        if lines and relative not in ALLOWED:
            offenders[relative] = lines
    assert offenders == {}
    assert _concurrent_imports(ROOT / PREPARATION)
    assert _concurrent_imports(ROOT / CHANNEL_DISPATCH)
