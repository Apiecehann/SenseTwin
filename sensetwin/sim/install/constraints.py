"""Version-constrained reproduction through the existing installer (docs/01-dependencies §15)."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess


def read_constraints(path):
    """A reproduction sheet contains exact named versions, not commands or URLs."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        req = Requirement(line)
        specs = tuple(req.specifier)
        if req.url or req.extras or req.marker or len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version:
            raise ValueError(f"reproduction constraints require name==version: {line}")
        name = canonicalize_name(req.name)
        if name in rows:
            raise ValueError(f"duplicate constraint: {name}")
        rows[name] = specs[0].version
    if not rows:
        raise ValueError(f"empty constraints file: {path}")
    return rows


def constrain_plan(plan, simulation="", converter=""):
    for path in (simulation, converter):
        if path:
            read_constraints(path)
    steps = tuple(
        replace(step, constraints=converter if step.environment else simulation)
        if step.operation == "install" and not step.bootstrap
        else step
        for step in plan.steps
    )
    return replace(plan, steps=steps)


def version_mismatches(expected, installed):
    from packaging.utils import canonicalize_name

    installed = {canonicalize_name(name): value for name, value in installed.items()}
    return [
        f"{name}: installed {installed[name]}, constrained to {version}"
        for name, version in expected.items()
        if name in installed and installed[name] != version
    ]


def check_constraints(path, executable):
    """Check the interpreter after installation, not metadata cached by this process."""
    expected = read_constraints(path)
    code = (
        "import importlib.metadata as m,json; "
        "print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()}))"
    )
    try:
        result = subprocess.run(
            [str(executable), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except subprocess.SubprocessError as exc:
        raise RuntimeError(f"cannot check constraints in {executable}: {exc}") from exc
    return version_mismatches(expected, json.loads(result.stdout))
