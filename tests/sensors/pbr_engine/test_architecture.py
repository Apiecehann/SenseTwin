"""Architecture invariants for the acoustic engine.

The engine is split into domain modules with a declared dependency direction.
This test reads the module-level import graph and fails when a change adds a
forbidden edge, an import cycle, a wildcard import, an eager domain package
initializer, or a module that pulls in too much of the engine.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import sensetwin.sensors.audio.pbr_engine as engine

PACKAGE = engine.__name__
ROOT = Path(engine.__file__).resolve().parent
DOMAINS = ("core", "material", "evidence", "physics", "extraction",
           "preparation", "render")
ALLOWED = {
    "core": set(),
    "material": {"core"},
    "evidence": {"core", "material"},
    "physics": {"core", "material"},
    # Extraction completes event kinematics through the physics helper; it
    # never compiles a plan and never imports render.
    "extraction": {"core", "material", "evidence", "physics"},
    "preparation": set(),
    "render": {"core", "material", "evidence", "physics", "preparation"},
}
FACADES = {
    "evidence_geometry", "distributed_contact", "presets", "si_materials",
    "usd_geometry", "loaded_contact", "granular_evidence",
    "deformation_evidence", "release_materials", "geometry_warnings",
    "sim_bridge", "flow",
}
MECHANISM_INITS = {
    "physics/body/__init__.py",
    "physics/impact/__init__.py",
    "physics/slide/__init__.py",
}


def _engine_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for filename in filenames:
            if filename.endswith(".py"):
                yield Path(dirpath, filename)


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _module_name(rel):
    if rel.endswith("/__init__.py"):
        rel = rel[: -len("/__init__.py")]
    elif rel == "__init__.py":
        return PACKAGE
    else:
        rel = rel[:-3]
    return PACKAGE + "." + rel.replace("/", ".")


def _package_parts(rel):
    parts = rel[:-3].split("/") if rel.endswith(".py") else rel.split("/")
    if parts[-1] == "__init__":
        return parts[:-1]
    return parts[:-1]


def _resolve(rel, node):
    """Return the absolute module name an import statement names.

    A relative import is relative to the importing module's package, not to
    the engine root: ``from ..physics.strike`` in ``extraction/extract.py``
    names ``pbr_engine.physics.strike``. The test has to build the same
    absolute name, otherwise every relative import looks like an unknown
    module and the dependency matrix silently passes.
    """
    if not node.level:
        return node.module or ""
    parts = _package_parts(rel)
    keep = len(parts) - (node.level - 1)
    base = parts[:keep]
    if node.module:
        base += node.module.split(".")
    return PACKAGE + "." + ".".join(base)


def _domain_of_target(base):
    if not base.startswith(PACKAGE + "."):
        return None
    rest = base[len(PACKAGE) + 1:]
    return rest.split(".")[0]


def _domain_of_file(rel):
    first = rel.split("/")[0]
    if rel == "supplement.py":
        return "supplement"
    return first if first in DOMAINS else "root"


def _module_imports(rel, source):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            yield node, _resolve(rel, node), False
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name, False


def _lazy_imports(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.col_offset > 0:
            yield node


def test_relative_imports_resolve_to_absolute_module_names():
    parent = ast.parse("from ..physics.strike import resolve_strike_kinematics").body[0]
    assert _resolve("extraction/extract.py", parent) == (
        PACKAGE + ".physics.strike"
    )
    root = ast.parse("from ....core.observation import X").body[0]
    assert _resolve("extraction/branches/contact/archive.py", root) == (
        PACKAGE + ".core.observation"
    )


def test_no_wildcard_imports():
    offenders = []
    for path in _engine_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(
                    alias.name == "*" for alias in node.names):
                offenders.append(_rel(path))
    assert not offenders, offenders


def test_domain_dependency_direction():
    offenders = []
    for path in _engine_files():
        rel = _rel(path)
        source_domain = _domain_of_file(rel)
        if source_domain in ("root", "supplement"):
            continue
        for node, base, _ in _module_imports(
                rel, path.read_text(encoding="utf-8")):
            target_domain = _domain_of_target(base)
            if target_domain is None or target_domain == source_domain:
                continue
            if target_domain not in ALLOWED[source_domain]:
                offenders.append((rel, node.lineno, base))
    assert not offenders, offenders


def test_domain_modules_do_not_import_root_facades():
    offenders = []
    for path in _engine_files():
        rel = _rel(path)
        if _domain_of_file(rel) == "root":
            continue
        for node, base, _ in _module_imports(
                rel, path.read_text(encoding="utf-8")):
            short = base[len(PACKAGE) + 1:] if base.startswith(PACKAGE + ".") else ""
            if short in FACADES:
                offenders.append((rel, node.lineno, short))
    assert not offenders, offenders


def test_module_import_graph_is_acyclic():
    files = {_module_name(_rel(path)): path for path in _engine_files()}
    adjacency = {name: set() for name in files}

    def resolve_name(name):
        parts = name.split(".")
        while parts:
            candidate = ".".join(parts)
            if candidate in files:
                return candidate
            parts.pop()
        return None

    for name, path in files.items():
        rel = _rel(path)
        for node, base, _ in _module_imports(
                rel, path.read_text(encoding="utf-8")):
            target = resolve_name(base)
            if target and target != name:
                adjacency[name].add(target)
    components = _strongly_connected(adjacency)
    cycles = [sorted(c) for c in components if len(c) > 1]
    assert not cycles, cycles


def _strongly_connected(adjacency):
    index, low = {}, {}
    stack, on_stack, output = [], set(), []
    counter = [0]

    def visit(node):
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for target in adjacency.get(node, ()):
            if target not in index:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in on_stack:
                low[node] = min(low[node], index[target])
        if low[node] == index[node]:
            component = []
            while True:
                target = stack.pop()
                on_stack.discard(target)
                component.append(target)
                if target == node:
                    break
            output.append(component)

    for node in adjacency:
        if node not in index:
            visit(node)
    return output


def test_lazy_imports_respect_the_dependency_matrix():
    offenders = []
    for path in _engine_files():
        rel = _rel(path)
        source_domain = _domain_of_file(rel)
        if source_domain in ("root", "supplement"):
            continue
        for node in _lazy_imports(path.read_text(encoding="utf-8")):
            base = _resolve(rel, node)
            target_domain = _domain_of_target(base)
            if target_domain is None or target_domain == source_domain:
                continue
            if target_domain not in ALLOWED[source_domain]:
                offenders.append((rel, node.lineno, base))
    assert not offenders, offenders


def test_domain_package_initializers_stay_lazy():
    offenders = []
    for domain in DOMAINS:
        path = ROOT / domain / "__init__.py"
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                offenders.append(f"{domain}/__init__.py")
    assert not offenders, offenders


def test_every_engine_module_imports():
    code = (
        "import importlib, pkgutil\n"
        f"import {PACKAGE} as p\n"
        f"for m in pkgutil.walk_packages(p.__path__, p.__name__ + '.'):\n"
        "    importlib.import_module(m.name)\n"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]


def _import_breadth(module):
    code = (
        "import sys\n"
        f"import {PACKAGE}.{module}\n"
        f"print(len([k for k in sys.modules if k.startswith('{PACKAGE}')]))"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    return int(result.stdout.strip())


def test_import_breadth_budget():
    budgets = {
        # The shared face vocabulary and its shape module are reachable
        # through the slide package, which the soft kernels import for
        # panel_radiation. The two-sided operator adds three modules inside
        # physics: the surface grids, the side/environment vocabulary and the
        # environment each built face states. The bench family reads the
        # label registry, so the loss stage can name the table's rigid modes.
        # The migrated families add the body compiler's scene source and the
        # scene-to-row bridge the compiler pairs records through. Spatial
        # listeners add the render listener API, its microphone contract and
        # the shared direct-propagation helpers. Explicit reference/absolute
        # phase adds one shared radiation-kernel module. The approved acoustic
        # frame contract and world-to-group coordinate transforms add
        # core.acoustic_frame and render.coordinates to this top-level closure.
        "render.soft": 70,
        "extraction.granular.solver": 40,
        # The plan orchestrator reaches contact law, radiation and assembly
        # steps. The one-assumption migration adds the face value, aperture
        # and body gain modules to that path, the two-sided operator the
        # surface-grid, side/environment and face-environment modules, and
        # the bench composition the table's mode-label registry. The migrated
        # families add the scene source the body compiler reads and the
        # scene-to-row bridge it pairs records through. Self-describing
        # generalized inertia adds one shared graph contract module. Compiled
        # banks now also expose the retargetable radiation-source contract.
        # Explicit reference/absolute phase adds one radiation-kernel module.
        "physics.impact.plan": 58,
        "evidence.apply": 30,
    }
    observed = {module: _import_breadth(module) for module in budgets}
    offenders = {
        module: (count, budgets[module])
        for module, count in observed.items()
        if count > budgets[module]
    }
    assert not offenders, {"measured": observed, "over_budget": offenders}


def test_engine_files_stay_under_the_size_limit():
    # The preset catalog is one authored data table; a line-count split would
    # invent a boundary the data does not have.
    exempt = {"material/preset/catalog.py"}
    offenders = [
        (_rel(path), len(path.read_text(encoding="utf-8").splitlines()))
        for path in _engine_files()
        if len(path.read_text(encoding="utf-8").splitlines()) >= 300
        and _rel(path) not in exempt
    ]
    assert not offenders, offenders


def test_the_group_layer_reads_no_shape_name():
    """A group composes whatever its scene states; it never asks what it is.

    A scene owns the shape knowledge, so a shape comparison in ``physics/group``
    would be a second scene table growing where the first one was deleted. A
    numpy ``array.shape`` compared with a number is not a shape name and stays.
    """
    offenders = []
    for path in _engine_files():
        if not _rel(path).startswith("physics/group/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and _compares_shape_name(node):
                offenders.append((_rel(path), node.lineno))
    assert not offenders, offenders


def _compares_shape_name(node: ast.Compare) -> bool:
    operands = [node.left, *node.comparators]
    named = [item for item in operands if isinstance(item, ast.Constant)
             and isinstance(item.value, str)]
    shapes = [item for item in operands
              if isinstance(item, ast.Attribute) and item.attr == "shape"]
    return bool(named and shapes)
