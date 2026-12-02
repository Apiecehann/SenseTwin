"""Command line for the asset cache: ``python -m assets <command>``.

Commands:

* ``list`` — the declared asset sets and their cache status.
* ``fetch [NAME ...]`` — download/copy them into the cache (``--force`` re-fetches everything).
* ``verify [NAME ...]`` — check completeness (``--digest`` also hashes every file).
* ``freeze [NAME ...]`` — print ``AssetFile(...)`` lines with real sizes and digests, to paste into
  :mod:`assets.manifest`.
* ``convert FILE ...`` — turn URDF/MJCF model files into spawnable USD in the cache (``--force`` converts again).

Exit codes: ``0`` success, ``1`` verification failure, ``2`` fetch/freeze/conversion failure. A usage error exits ``2``
as well, but from ``argparse`` itself — :func:`main` never returns it.
"""

from __future__ import annotations

import argparse
import sys

from sensetwin.assets.cache import CacheStatus, cache_root, verify_asset
from sensetwin.assets.fetch import AssetFetchError, fetch_all, freeze_source_lines
from sensetwin.assets.manifest import AssetSpec, get_spec, spec_names
from sensetwin.assets.models import cached_model_usd, converted_usd_path, model_cache_entry
from sensetwin.sim.install.models import (
    ModelConversionError,
    ModelFormatError,
)

__all__ = ["main"]

_STATUS_MARK = {
    CacheStatus.COMPLETE: "ok",
    CacheStatus.PARTIAL: "PARTIAL",
    CacheStatus.MISSING: "missing",
}


def _selected(names: list[str] | None) -> list[AssetSpec]:
    """Resolves the requested asset names, defaulting to every declared set.

    Args:
        names: Names from the command line, or ``None``.

    Returns:
        The selected asset specifications.
    """
    return [get_spec(name) for name in (names or spec_names())]


def _cmd_list(args: argparse.Namespace) -> int:
    """Implements ``list``.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    root = cache_root(args.root)
    print(f"cache root: {root}")
    for spec in _selected(args.names):
        status, statuses = verify_asset(spec, root, check_digest=args.digest)
        present = sum(1 for s in statuses if s.present)
        frozen = sum(1 for f in spec.files if f.sha256 is not None)
        print(
            f"  [{_STATUS_MARK[status]:>7}] {spec.name:<14} {present}/{len(spec.files)} files, "
            f"{spec.total_bytes / 1e6:6.1f} MB declared, {frozen}/{len(spec.files)} frozen, {spec.provenance.value}"
        )
        if args.verbose and spec.note:
            print(f"            {spec.note}")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    """Implements ``fetch``.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    try:
        results = fetch_all(args.names, args.root, force=args.force, verbose=not args.quiet)
    except AssetFetchError as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 2
    failed = [name for name, status in results.items() if status is not CacheStatus.COMPLETE]
    for name, status in results.items():
        print(f"  [{_STATUS_MARK[status]:>7}] {name}")
    return 0 if not failed else 2


def _cmd_verify(args: argparse.Namespace) -> int:
    """Implements ``verify``.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    root = cache_root(args.root)
    failures = 0
    for spec in _selected(args.names):
        status, statuses = verify_asset(spec, root, check_digest=args.digest)
        print(f"  [{_STATUS_MARK[status]:>7}] {spec.name}")
        for declared, result in zip(spec.files, statuses):
            if result.ok:
                continue
            if not result.present:
                reason = "absent"
            elif not result.size_ok:
                reason = f"size {result.size} != {declared.size}"
            else:
                reason = "digest mismatch"
            print(f"            {result.relative_path}: {reason}")
            failures += 1
    return 0 if failures == 0 else 1


def _cmd_freeze(args: argparse.Namespace) -> int:
    """Implements ``freeze``.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    try:
        for spec in _selected(args.names):
            print(f"# {spec.name}")
            for line in freeze_source_lines(spec, args.root):
                print(line)
    except AssetFetchError as exc:
        print(f"freeze failed: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    """Implements ``convert``.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code: ``0`` when every named file converted or was already converted, ``2`` otherwise.
    """
    failures = 0
    for source in args.files:
        try:
            entry = model_cache_entry(source, args.root)
            already = cached_model_usd(entry) is not None
            usd = converted_usd_path(source, root=args.root, force=args.force)
        except (ModelConversionError, ModelFormatError) as exc:
            print(f"convert failed: {exc}", file=sys.stderr)
            failures += 1
            continue
        verb = "converted" if args.force or not already else "cached"
        print(f"  [{verb:>9}] {source} -> {usd}")
    return 0 if failures == 0 else 2


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="python -m sensetwin.assets", description="Local asset cache for SenseTwin.")
    parser.add_argument("--root", default=None, help="cache root override (default: $OSL_ASSETS or <repo>/assets)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="show declared assets and their cache status")
    p_list.add_argument("names", nargs="*", help="asset names (default: all)")
    p_list.add_argument("--digest", action="store_true", help="also hash every present file")
    p_list.add_argument("-v", "--verbose", action="store_true", help="print each set's note")
    p_list.set_defaults(func=_cmd_list)

    p_fetch = sub.add_parser("fetch", help="populate the cache")
    p_fetch.add_argument("names", nargs="*", help="asset names (default: all)")
    p_fetch.add_argument("--force", action="store_true", help="re-fetch files that already verify")
    p_fetch.add_argument("-q", "--quiet", action="store_true", help="no per-file progress")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_verify = sub.add_parser("verify", help="check the cache")
    p_verify.add_argument("names", nargs="*", help="asset names (default: all)")
    p_verify.add_argument("--digest", action="store_true", help="also hash every present file")
    p_verify.set_defaults(func=_cmd_verify)

    p_freeze = sub.add_parser("freeze", help="print manifest lines with real sizes and digests")
    p_freeze.add_argument("names", nargs="*", help="asset names (default: all)")
    p_freeze.set_defaults(func=_cmd_freeze)

    p_convert = sub.add_parser("convert", help="turn URDF/MJCF model files into spawnable USD")
    p_convert.add_argument("files", nargs="+", help="model files (.urdf, .xml, .mjcf)")
    p_convert.add_argument("--force", action="store_true", help="convert again even when the entry is cached")
    p_convert.set_defaults(func=_cmd_convert)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs the CLI.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code.
    """
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
