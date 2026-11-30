"""Dev tool: verify that a cached asset set composes offline (no app, no network).

An asset set is only useful if OpenUSD can open its root layer and resolve every *physics/geometry* dependency while
the machine is offline. This walks the composed layer stack with ``pxr`` and separates two classes of dependency:

* **problems** — unresolved USD layers, or layers/assets that live outside the local cache. These break the
  simulator; the tool exits non-zero.
* **render-only warnings** — unresolved non-USD assets such as ``OmniPBR.mdl`` materials and textures. The cups have
  exactly one of these. They need an MDL resolver this stack does not have and do not affect physics, so they are
  reported but do not fail the check.

It also prints the default prim, up axis and meters-per-unit of each root layer, so a wrong convention is caught here
rather than as a confusing spawn failure.

``pxr`` is a dev-time dependency of *this tool only* — the :mod:`assets` package itself stays stdlib. Usage::

    python tools/asset_closure.py             # every declared set
    python tools/asset_closure.py cups        # one set
    python tools/asset_closure.py --strict    # render-only warnings fail too

``--help`` needs no ``pxr``, so the usage is readable on a machine that cannot run the check.

Exit code 0 when there are no problems, 1 otherwise, 3 when ``pxr`` is unavailable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assets.cache import cache_root, local_path_of  # noqa: E402
from assets.manifest import AssetSpec, get_spec, spec_names  # noqa: E402

try:
    from pxr import Usd, UsdUtils  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - tool only
    Usd = UsdUtils = None  # type: ignore[assignment]

_USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")


def _identifier(dependency: object) -> str:
    """Returns a stable string identity for a dependency that may be a string or a USD layer.

    Args:
        dependency: A path string, a URL, or an ``Sdf.Layer``.

    Returns:
        The real path if the layer has one, else its identifier or string form.
    """
    if isinstance(dependency, str):
        return dependency
    real_path = getattr(dependency, "realPath", "") or ""
    return real_path or getattr(dependency, "identifier", str(dependency))


def _classify(dependency: str, cache_dir: Path) -> str:
    """Classifies one USD dependency as ``local``, ``remote`` or ``outside``.

    Args:
        dependency: The dependency path or URL.
        cache_dir: Directory of the asset set in the cache.

    Returns:
        One of ``"local"``, ``"remote"``, ``"outside"``.
    """
    if dependency.startswith(("http://", "https://", "omniverse://")):
        return "remote"
    path = Path(dependency.replace("file:", ""))
    try:
        path.resolve().relative_to(cache_dir.resolve())
    except ValueError:
        return "outside"
    return "local"


def _is_usd(dependency: str) -> bool:
    """Whether a dependency is a USD layer (as opposed to a texture or shader).

    Args:
        dependency: The dependency path.

    Returns:
        ``True`` for USD layer paths.
    """
    return dependency.lower().endswith(_USD_SUFFIXES)


def check(spec: AssetSpec, root: str | Path | None = None) -> tuple[int, int]:
    """Checks one asset set.

    Args:
        spec: The asset set to check.
        root: Cache root override.

    Returns:
        A ``(problems, warnings)`` pair, counted apart: whether a render-only warning is a failure is the caller's
        decision (``--strict``), not this function's.
    """
    cache_dir = cache_root(root) / spec.name
    print(f"\n=== {spec.name}: {len(spec.files)} files in {cache_dir}")

    problems = warnings = 0
    for relative in spec.root_layers:
        root_layer = local_path_of(spec, relative, root)
        try:
            stage = Usd.Stage.Open(str(root_layer), Usd.Stage.LoadNone)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the sweep
            print(f"  ! {root_layer.name}: cannot open: {exc}")
            problems += 1
            continue

        from pxr import UsdGeom  # type: ignore[import-not-found]

        default_prim = stage.GetDefaultPrim()
        print(
            f"  {root_layer.name}: default prim={default_prim.GetName() or '<none>'}, "
            f"up={UsdGeom.GetStageUpAxis(stage) or '<unset>'}, mpu={stage.GetMetadata('metersPerUnit')}"
        )

        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(root_layer))
        inside = 0
        for dependency in list(layers) + list(assets):
            identifier = _identifier(dependency)
            kind = _classify(identifier, cache_dir)
            if kind == "local":
                inside += 1
            elif _is_usd(identifier):
                problems += 1
                print(f"      {kind.upper():<8} {identifier}")
            else:
                warnings += 1
                print(f"      {kind.upper():<8} (render-only) {identifier}")
        for dependency in unresolved:
            if _is_usd(dependency):
                problems += 1
                print(f"      UNRESOLVED {dependency}")
            else:
                warnings += 1
                print(f"      UNRESOLVED (render-only) {dependency}")

        print(
            f"      {len(layers)} layers + {len(assets)} assets: {inside} inside the cache, "
            f"{len(unresolved)} unresolved"
        )
    return problems, warnings


def parser() -> argparse.ArgumentParser:
    """Returns the command line: which sets to check, and whether a warning is a failure.

    Returns:
        The parser, so ``--help`` is answerable before ``pxr`` is imported.
    """
    found = argparse.ArgumentParser(prog="asset_closure.py", description=__doc__.splitlines()[0])
    found.add_argument(
        "sets",
        nargs="*",
        default=[],
        metavar="SET",
        help="asset sets to check by name (default: every declared set)",
    )
    found.add_argument(
        "--strict", default=False, action=argparse.BooleanOptionalAction, help="render-only warnings fail the check too"
    )
    return found


def main(argv: list[str] | None = None) -> int:
    """Runs the closure check.

    Args:
        argv: Command line arguments after the program name; ``None`` reads ``sys.argv``.

    Returns:
        Exit code: 0 when no physics/geometry dependency is missing, 1 when one is, 3 without ``pxr``.
    """
    args = parser().parse_args(argv)
    if Usd is None:  # pragma: no cover - tool only
        print("pxr (OpenUSD) is required by this tool: install the declared usd-core pin")
        return 3
    names = list(args.sets) or list(spec_names())
    problems = warnings = 0
    for name in names:
        found_problems, found_warnings = check(get_spec(name))
        problems += found_problems
        warnings += found_warnings
    failed = problems + warnings if args.strict else problems
    verdict = "FAIL" if failed else "OK"
    counted = " (--strict: a render-only warning fails too)" if args.strict else ""
    print(f"\n{verdict}: {problems} problems, {warnings} render-only warnings{counted}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
