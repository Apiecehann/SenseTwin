"""What the seam resolves and the tier it serves: OSL-VER-003, 004 and 005.

The physics backend, the warp-first environment symbols and the vision ladder are one question asked three ways — does
the symbol table resolve to the package this framework is built on — and all three are answerable before a scene is
built, which is why they are judged here rather than in a run.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.install.checks_remedy import _install_command
from sensetwin.sim.install.checks_report import CheckResult, Severity
from sensetwin.sim.install.facts import RENDERER_TYPE, VISION_TIERS, RuntimeFacts, RuntimeProfile
from sensetwin.sim.install.pins import pin_for


def _check_physics(facts: RuntimeFacts, physics: Any | None) -> CheckResult:
    """OSL-VER-003: the physics a run resolves to is Newton, not PhysX."""
    if physics is not None:
        module = type(physics).__module__
        name = type(physics).__name__
        if not module.startswith("isaaclab_newton"):
            return CheckResult(
                code="OSL-VER-003",
                severity=Severity.FAIL,
                title=f"the physics object is {module}.{name}, which is not the Newton backend",
                detail="the runtime decision is Newton only: a PhysX manager solves a different problem",
                remedy="name physics=newton_mjwarp on the task, or use a task config that does",
                evidence={"physics_module": module, "physics_class": name},
            )
        return CheckResult(
            code="OSL-VER-003",
            severity=Severity.OK,
            title=f"the built physics is {name}",
            detail=f"from {module}, with newton {facts.version_of('newton')}",
            evidence={"physics_module": module, "physics_class": name},
        )

    from sensetwin.sim.backends._upstream import resolve_upstream

    resolved = resolve_upstream("NewtonCfg", "MJWarpSolverCfg", "NewtonManager")
    unresolved = [symbol for symbol, where in resolved.items() if where.startswith("UNRESOLVED")]
    if unresolved:
        return CheckResult(
            code="OSL-VER-003",
            severity=Severity.FAIL,
            title=f"the Newton physics classes do not resolve: {', '.join(sorted(unresolved))}",
            detail="; ".join(f"{symbol}: {resolved[symbol]}" for symbol in sorted(unresolved)),
            remedy=_install_command(pin_for("isaaclab_newton")),
            evidence={"resolved": resolved},
        )
    elsewhere = {
        symbol: where for symbol, where in resolved.items() if not where.startswith("isaaclab_newton")
    }
    if elsewhere:
        return CheckResult(
            code="OSL-VER-003",
            severity=Severity.FAIL,
            title="a physics symbol resolved to a package other than isaaclab_newton",
            detail="; ".join(f"{symbol} -> {where}" for symbol, where in sorted(elsewhere.items())),
            remedy="check deps._upstream's candidate order: the Newton module has to come first",
            evidence={"resolved": resolved},
        )
    return CheckResult(
        code="OSL-VER-003",
        severity=Severity.OK,
        title="the seam resolves its physics to isaaclab_newton",
        detail=f"{resolved['NewtonCfg']}, newton {facts.version_of('newton')}",
        evidence={"resolved": resolved},
    )


def _check_frontend() -> CheckResult:
    """OSL-VER-004: the environment path resolves to the warp-first package, not the stable one."""
    from sensetwin.sim.backends._upstream import resolve_upstream

    names = ("ManagerBasedEnvWarp", "ManagerBasedRLEnvWarp", "DirectRLEnvWarp", "ObservationTermCfg")
    resolved = resolve_upstream(*names)
    wrong = {name: where for name, where in resolved.items() if not where.startswith("isaaclab_experimental")}
    if wrong:
        return CheckResult(
            code="OSL-VER-004",
            severity=Severity.FAIL,
            title=f"{len(wrong)} of {len(names)} environment symbols did not resolve to the warp-first package",
            detail="; ".join(f"{name} -> {where}" for name, where in sorted(wrong.items())),
            remedy="reinstall isaaclab_experimental from the vendored checkout: the stable manager environments are "
            "not a supported runtime here",
            evidence={"resolved": resolved},
        )
    return CheckResult(
        code="OSL-VER-004",
        severity=Severity.OK,
        title=f"all {len(names)} environment symbols resolve to isaaclab_experimental",
        evidence={"resolved": resolved},
    )


def _check_vision(profile: RuntimeProfile) -> CheckResult:
    """OSL-VER-005: the vision tier is one the renderer serves.

    The renderer is not a choice — :data:`deps.facts.RENDERER_TYPE` is Newton's Warp tracer and the stack carries no
    other — so what is left to judge is the tier the run asked for, against the one ladder in
    :data:`deps.facts.VISION_TIERS`. The tier this refuses by name is ``rgbd-segmentation``: the tracer publishes no
    segmentation, and the renderer that did needed a Kit app.
    """
    if profile.vision_tier not in VISION_TIERS:
        return CheckResult(
            code="OSL-VER-005",
            severity=Severity.FAIL,
            title=f"unknown vision tier {profile.vision_tier!r}",
            detail=(
                f"this framework declares {', '.join(VISION_TIERS)} (docs/01-dependencies §2). Segmentation "
                f"is not among them: {RENDERER_TYPE} publishes rgb, depth and normals, and the renderer that published "
                "segmentation was the RTX one, which needs a Kit app this stack does not install"
            ),
            remedy=f"select one of {', '.join(VISION_TIERS)}",
            evidence={"vision_tier": profile.vision_tier},
        )
    served = profile.data_types()
    return CheckResult(
        code="OSL-VER-005",
        severity=Severity.OK,
        title=f"{RENDERER_TYPE} serves the {profile.vision_tier} tier",
        detail=f"data types: {', '.join(served) if served else 'none'}",
        evidence={"renderer": RENDERER_TYPE, "vision_tier": profile.vision_tier, "served": list(served)},
    )
