"""What the machine provides: the declared packages, the wheel torch was built as, and the asset cache.

OSL-VER-001, 011 and 010 — what is on the machine rather than what the run asked for: a distribution that is missing or
cannot be imported, a wheel that is the wrong build for the same version, and the root a run fetches its USD assets
into. 001 and 010 are answerable from metadata and the filesystem alone, so the shallow probe evaluates them too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from sensetwin.sim.install.checks_remedy import _acquire_command, _install_command, _route, _severity_for
from sensetwin.sim.install.checks_report import CheckResult, Severity
from sensetwin.sim.install.facts import RuntimeFacts
from sensetwin.sim.install.install_policy import torch_repair_reason
from sensetwin.sim.install.pins import Pin, application_note, pin_for


def _check_presence(facts: RuntimeFacts, pins: Sequence[Pin]) -> CheckResult:
    """OSL-VER-001: every declared dependency the machine's paths require is installed *and* importable.

    `pins` is the judged set rather than the table, because a rendering path nobody chose is not a gap: its packages
    are not missing, they are not this machine's (``deps.pins.pins_for_paths``).
    """
    judged = {pin.dist for pin in pins}
    missing = tuple(entry for entry in facts.missing() if entry.dist in judged)
    if not missing:
        return CheckResult(
            code="OSL-VER-001",
            severity=Severity.OK,
            title=f"all {len(pins)} dependencies are installed and importable",
            evidence={"judged": len(pins)},
        )
    severity = min((_severity_for(entry.tier) for entry in missing), key=lambda value: value.rank)
    reasons: list[str] = []
    remedies: list[str] = []
    for entry in missing:
        pin = next(pin for pin in pins if pin.dist == entry.dist)
        if not entry.installed:
            why = f"no release is named by {pin.app}" if pin.app else "not installed"
        elif not entry.editable_present:
            why = f"editable checkout missing: {entry.editable_path}"
        else:
            why = f"import fails ({entry.import_error})"
        if pin.carried:
            # Where it comes from, so that a reader who never named this package knows why it is expected at all.
            why += f", normally carried by {_route(pin)}"
        reasons.append(f"{entry.dist} ({entry.tier.value}): {why}")
        absent_checkout = pin.editable and not entry.editable_present
        if pin.app:
            # An application is not acquired by a command, so the remedy is the route rather than a line to paste:
            # the same sentence the plan skips on and `--roots` prints (`deps.pins.application_note`).
            remedies.append(application_note(pin))
        else:
            remedies.append(
                _acquire_command(pin, cuda=facts.driver_cuda)
                if absent_checkout
                else _install_command(pin, cuda=facts.driver_cuda)
            )
    return CheckResult(
        code="OSL-VER-001",
        severity=severity,
        title=f"{len(missing)} of {len(pins)} judged dependencies are unusable",
        detail="; ".join(reasons),
        remedy=" && ".join(dict.fromkeys(remedies)),
        evidence={
            "missing": [
                {
                    "dist": entry.dist,
                    "tier": entry.tier.value,
                    "installed": entry.installed,
                    "importable": entry.importable,
                }
                for entry in missing
            ]
        },
    )


def _check_torch_build(facts: RuntimeFacts) -> CheckResult:
    """OSL-VER-011: reject a known CUDA build mismatch, independently of device availability.

    A version range alone cannot distinguish the CUDA wheel families. Unknown
    device failures remain the device check's finding, not a reason to reinstall.
    """
    entry = facts.distributions.get("torch")
    if entry is None or not entry.installed:
        return CheckResult(
            code="OSL-VER-011",
            severity=Severity.OK,
            title="torch is not installed, so there is no build to judge",
            evidence={"installed": False},
        )
    problem = torch_repair_reason(facts)
    if not problem:
        return CheckResult(
            code="OSL-VER-011",
            severity=Severity.OK,
            title=f"torch {entry.version or '?'}: no known CUDA build mismatch (device availability is checked separately)",
            evidence={
                "torch": entry.version,
                "cuda": facts.cuda_version,
                "device": facts.gpu_name,
                "driver_cuda": facts.driver_cuda,
            },
        )
    return CheckResult(
        code="OSL-VER-011",
        severity=Severity.FAIL,
        title="torch build does not match the CUDA environment",
        detail=problem,
        remedy="uv run python tools/deps.py --renderers none",
        evidence={"torch": entry.version, "cuda": facts.cuda_version,
                  "device": facts.gpu_name, "driver_cuda": facts.driver_cuda},
    )


def _check_assets(asset_root: Path | None, facts: RuntimeFacts) -> CheckResult:
    """OSL-VER-010: the asset root resolves, and — when the probe looked — a USD stage can be built here."""
    if facts.deep and not facts.usd:
        return CheckResult(
            code="OSL-VER-010",
            severity=Severity.FAIL,
            title="USD does not import, so no stage can be built",
            detail="pxr comes from usd-core, and every scene in this framework is USD before it is a model",
            remedy=_install_command(pin_for("usd-core")),
            evidence={"usd": False, "asset_root": None if asset_root is None else str(asset_root)},
        )
    usd_line = "USD stage available" if facts.deep else "USD was not probed at this depth"
    if asset_root is None:
        return CheckResult(
            code="OSL-VER-010",
            severity=Severity.OK,
            title="no asset root was named, so the cache was not judged",
            detail=f"{usd_line}; name a root with --root or $OSL_ASSETS to have the cache checked as well",
            evidence={"usd": facts.usd if facts.deep else None, "asset_root": None},
        )
    if not asset_root.is_dir():
        return CheckResult(
            code="OSL-VER-010",
            severity=Severity.WARN,
            title=f"the asset root does not exist: {asset_root}",
            detail="the cache is fetched into it on demand, so this is a warning rather than a refusal",
            remedy="python -m sensetwin.assets fetch",
            evidence={"asset_root": str(asset_root), "exists": False},
        )
    entries = [entry for entry in asset_root.iterdir() if not entry.name.startswith(".")]
    if not entries:
        return CheckResult(
            code="OSL-VER-010",
            severity=Severity.WARN,
            title=f"the asset root is empty: {asset_root}",
            detail="a task that needs a USD asset refuses to build rather than falling back to a proxy silently",
            remedy="python -m sensetwin.assets fetch",
            evidence={"asset_root": str(asset_root), "entries": 0},
        )
    return CheckResult(
        code="OSL-VER-010",
        severity=Severity.OK,
        title=f"the asset root resolves with {len(entries)} entries",
        detail=f"{asset_root}; {usd_line}",
        evidence={"asset_root": str(asset_root), "entries": len(entries)},
    )
