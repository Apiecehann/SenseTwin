"""The separate USD converter environment (docs/01-dependencies section 16)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable

ENVIRONMENT = "model-converters"
RESULT_PREFIX = "OSL_CONVERTER_RESULT="


def environment_root(executable: str | None = None) -> Path:
    """Locate a tool environment inside the active virtual environment."""
    prefix = Path(sys.prefix) if executable is None else Path(executable).absolute().parent.parent
    return prefix / ENVIRONMENT


def environment_python(executable: str | None = None) -> Path:
    root = environment_root(executable)
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def request_worker(request: dict, *, executable: str | None = None, timeout: float = 120) -> dict:
    """Call the isolated interpreter without inheriting another Python import path."""
    python = environment_python(executable)
    if not python.is_file():
        raise RuntimeError(f"converter environment is missing: {python}; run python tools/deps.py")
    environment = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PXR_PLUGINPATH_NAME"):
        environment.pop(name, None)
    completed = subprocess.run(
        [str(python), "-I", str(Path(__file__).with_name("converter_worker.py"))],
        input=json.dumps(request), capture_output=True, text=True,
        env=environment, timeout=timeout, check=False,
    )
    messages = [
        line[len(RESULT_PREFIX):] for line in completed.stdout.splitlines()
        if line.startswith(RESULT_PREFIX)
    ]
    if not messages:
        raise RuntimeError(
            f"converter worker exited with {completed.returncode}: "
            f"{completed.stderr[-3000:] or completed.stdout[-3000:] or 'no result'}"
        )
    response = json.loads(messages[-1])
    if completed.returncode or not response.get("ok"):
        raise RuntimeError(response.get("error", completed.stderr[-3000:]))
    return response["result"]


def probe_environment(pins: Iterable, *, deep: bool, executable: str | None = None) -> dict:
    """Check the environment that will actually perform conversion."""
    pins = tuple(pins)
    if not pins:
        return {}
    payload = {
        "operation": "probe", "deep": deep,
        "pins": [
            {"dist": pin.dist, "imports": list(pin.imports),
             "features": [{"module": f.module, "attribute": f.attribute} for f in pin.features]}
            for pin in pins
        ],
    }
    try:
        return request_worker(payload, executable=executable, timeout=60)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {
            pin.dist: {"version": None, "installed": False, "importable": False,
                       "import_error": str(exc), "features": {}}
            for pin in pins
        }


def converted_path(fmt: str, source: str, output: str, comment: str) -> str:
    result = request_worker({
        "operation": "convert", "format": fmt,
        "source": str(Path(source).absolute()), "output": str(Path(output).absolute()),
        "comment": comment,
    })
    return result["path"]
