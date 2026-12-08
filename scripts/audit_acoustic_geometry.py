"""Audit declared versus assumed contact body shapes.

Declared shapes are trusted by the engine. This audit reports two weaker
cases across a release tree:

* contact bodies whose scene declares no shape, so the engine assumed one at
  render time (``GeometryFallbackWarning`` territory);
* declared shapes outside the engine's shape registry, which an extraction
  run with ``audit_geometry=True`` reports as ``GeometryAuditWarning``.

Exit codes: ``0`` no findings, ``1`` findings, ``2`` the release tree is not
configured (``SENSETWIN_SONIC_BENCH_ROOT`` unset and no ``--root``).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sensetwin.sensors.audio.pbr_engine.geometry_warnings import (  # noqa: E402
    KNOWN_SHAPES)


MANIFEST_GLOBS = (
    "channel-release*/**/manifests/*.json",
    "**/manifests/*release*.json",
    "**/manifest_*.json",
)
BODY_ROLES = ("specimen", "support")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None,
                    help="release tree root (defaults to "
                         "SENSETWIN_SONIC_BENCH_ROOT)")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write the report to this path")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many manifest rows (0 = all)")
    return ap.parse_args(argv)


def release_root(args):
    if args.root is not None:
        return Path(args.root)
    env = os.environ.get("SENSETWIN_SONIC_BENCH_ROOT")
    return Path(env) if env else None


def manifest_paths(root: Path):
    seen = set()
    for pattern in MANIFEST_GLOBS:
        for path in sorted(root.glob(pattern)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            yield path


def rows_of(document):
    if isinstance(document.get("slots"), list):
        return document["slots"]
    if isinstance(document.get("tasks"), list):
        return document["tasks"]
    return []


def audit_scene(bodies):
    """Report the declared-shape findings for one scene body table."""
    fallback, unknown = [], []
    for role in BODY_ROLES:
        body = bodies.get(role) or {}
        shape = body.get("shape")
        if not shape:
            fallback.append(role)
        elif not isinstance(shape, str) or shape not in KNOWN_SHAPES:
            unknown.append(f"{role}:{shape!r}")
    return fallback, unknown


def scan(root: Path, limit: int = 0):
    findings = []
    scanned = 0
    for path in manifest_paths(root):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            findings.append(dict(file=str(path), row="", issue="unreadable",
                                 detail=str(error)))
            continue
        for row in rows_of(document):
            scanned += 1
            bodies = row.get("scene_bodies") or {}
            fallback, unknown = audit_scene(bodies)
            label = f"{row.get('id', '')}:{row.get('variant', '')}"
            for role in fallback:
                findings.append(dict(file=str(path), row=label,
                                     issue="fallback_shape", detail=role))
            for detail in unknown:
                findings.append(dict(file=str(path), row=label,
                                     issue="unknown_shape", detail=detail))
            if limit and scanned >= limit:
                return findings, scanned
    return findings, scanned


def main(argv=None) -> int:
    args = parse_args(argv)
    root = release_root(args)
    if root is None:
        print("SENSETWIN_SONIC_BENCH_ROOT is not set; pass --root to audit a "
              "release tree", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"release tree not found: {root}", file=sys.stderr)
        return 2
    findings, scanned = scan(root, args.limit)
    report = dict(root=str(root), rows=scanned, findings=findings)
    print(f"[GEOMETRY AUDIT] {scanned} manifest rows, {len(findings)} findings")
    for finding in findings[:40]:
        print(f"  {finding['issue']:16s} {finding['row']:20s} "
              f"{finding['detail']}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

