"""What the device offers: OSL-VER-007 and OSL-VER-008, the warp path and the memory a run asks for.

Both read the same probe and both are about the card rather than the code: whether a CUDA device is visible and new
enough for Warp, and whether the run's declared VRAM budget fits in what is free. A machine that fails either builds
nothing, so neither is a question the shallow probe can answer.
"""

from __future__ import annotations

from sensetwin.sim.install.checks_remedy import _install_command
from sensetwin.sim.install.checks_report import CheckResult, Severity
from sensetwin.sim.install.facts import RuntimeFacts, RuntimeProfile
from sensetwin.sim.install.pins import pin_for


def _check_device(profile: RuntimeProfile, facts: RuntimeFacts) -> CheckResult:
    """OSL-VER-007: the named device can carry the warp path."""
    if profile.device.startswith("cpu"):
        return CheckResult(
            code="OSL-VER-007",
            severity=Severity.FAIL,
            title=f"device {profile.device!r} cannot carry the warp path",
            detail="the warp-first environments and MJWarp solve on the device; there is no CPU tier here",
            remedy="name a CUDA device (cuda:0), or leave the instance config's device alone",
            evidence={"device": profile.device},
        )
    if not facts.cuda_available:
        return CheckResult(
            code="OSL-VER-007",
            severity=Severity.FAIL,
            title="no CUDA device is visible to torch",
            detail=f"torch {facts.torch_version} reports cuda available = False, built against CUDA {facts.cuda_version}",
            remedy=_install_command(pin_for("torch")),
            evidence={"device": profile.device, "torch": facts.torch_version, "cuda_version": facts.cuda_version},
        )
    capability = facts.compute_capability or (0, 0)
    if capability < (5, 0):
        return CheckResult(
            code="OSL-VER-007",
            severity=Severity.FAIL,
            title=f"{facts.gpu_name} is sm_{capability[0]}{capability[1]}, older than Warp supports",
            detail="Warp's CUDA backend needs Maxwell or newer",
            remedy="run on a Maxwell-or-newer NVIDIA device",
            evidence={"compute_capability": list(capability)},
        )
    return CheckResult(
        code="OSL-VER-007",
        severity=Severity.OK,
        title=f"{facts.gpu_name} carries the warp path",
        detail=f"sm_{capability[0]}{capability[1]}, {facts.multi_processor_count} SMs, CUDA {facts.cuda_version}",
        evidence={
            "device": profile.device,
            "compute_capability": list(capability),
            "multi_processor_count": facts.multi_processor_count,
        },
    )


def _check_vram(profile: RuntimeProfile, facts: RuntimeFacts) -> CheckResult:
    """OSL-VER-008: what a run asks for fits in what the card has free."""
    if profile.vram_mib is None:
        return CheckResult(
            code="OSL-VER-008",
            severity=Severity.OK,
            title="no VRAM budget was declared, so nothing was compared",
            detail=(
                f"{facts.gpu_name} has {facts.gpu_total_mib:.0f} MiB with {facts.gpu_free_mib:.0f} MiB free; a task's "
                "own budget follows from its environment count"
            ),
            evidence={"declared_mib": None, "free_mib": round(facts.gpu_free_mib, 1)},
        )
    if profile.vram_mib > facts.gpu_free_mib:
        return CheckResult(
            code="OSL-VER-008",
            severity=Severity.WARN,
            title=f"the run wants {profile.vram_mib:.0f} MiB and {facts.gpu_free_mib:.0f} MiB is free",
            detail=(
                f"{facts.gpu_name}: {facts.gpu_total_mib:.0f} MiB total. Measured on this stack: about 1.35 GiB plus "
                "~7 MB per environment, so the width a run can take is set by memory rather than by time"
            ),
            remedy="lower --num-envs, or free the card before starting",
            evidence={"declared_mib": profile.vram_mib, "free_mib": round(facts.gpu_free_mib, 1)},
        )
    return CheckResult(
        code="OSL-VER-008",
        severity=Severity.OK,
        title=f"{profile.vram_mib:.0f} MiB wanted, {facts.gpu_free_mib:.0f} MiB free",
        detail=f"{facts.gpu_name}, {facts.gpu_total_mib:.0f} MiB total",
        evidence={"declared_mib": profile.vram_mib, "free_mib": round(facts.gpu_free_mib, 1)},
    )
