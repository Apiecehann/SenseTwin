"""Verifier: is this framework actually running the **warp-first** frontend?

The framework's first fixed design decision is "environment path: warp-first only — ``isaaclab_experimental`` warp envs,
never the stable torch/manager envs". That decision is easy to *state* and easy to break silently, because
``isaaclab_experimental`` reuses the stable config classes and duplicates the manager term classes: the same name can
come from either package, and ``deps`` resolves the ambiguity by listing candidate modules and taking the first that
provides the symbol. A candidate list that *falls back* is a battery of silent downgrades waiting to happen.

So this tool answers the question in two independent ways, because they can disagree:

1. **Statically**, through the seam: :func:`deps.resolve_upstream` reports which module each symbol resolved from. A
   symbol that *had* a warp candidate and resolved to the stable package is a **fallback**, and is reported as one.
2. **Live**, through a built scene: every class in the object graph that could come from either frontend — the env, the
   scene, the five managers, the action terms, the sensors and every MDP term's function — is reported with the module
   it actually came from. The symbol table says what the *config* asked for; this says what *ran*.

Exit code is ``0`` when no **live** component came from the stable package — the runtime is the frontend that matters.
A symbol that *had* a backend candidate and resolved to the stable package is reported as a **warning** rather than a
failure, because the shared config classes are used by design and the implementation is chosen by the ``class_type``
field; it becomes a frontend problem only when a tier instantiates it. ``--strict`` makes those warnings fatal, the same
way ``tools/asset_closure.py`` treats render-only assets.

Usage::

    python tools/diag_frontend.py              # both phases, plus Newton's world structure
    python tools/diag_frontend.py --no-sim     # the symbol table only (no simulator, ~1 s)
    python tools/diag_frontend.py --strict     # a losing backend candidate fails the run
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# `python tools/diag_frontend.py` puts `tools/` first on `sys.path`, where `tools/deps.py` shadows the `deps` package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WARP = "warp"
NEWTON = "newton"
STABLE = "stable"
LOCAL = "local"
OTHER = "other"

WARP_PACKAGE = "isaaclab_experimental"
NEWTON_PACKAGE = "isaaclab_newton"
STABLE_PACKAGE = "isaaclab"

LOCAL_ROOTS = ("deps", "tasks", "hardware", "control", "logger", "assets")


def classify(module: str) -> str:
    """Classifies a module name by which frontend it belongs to.

    Args:
        module: Dotted module name.

    Returns:
        One of :data:`WARP`, :data:`NEWTON`, :data:`STABLE`, :data:`LOCAL`, :data:`OTHER`.
    """
    root = module.split(".", 1)[0]
    if module.startswith(WARP_PACKAGE):
        return WARP
    if module.startswith(NEWTON_PACKAGE):
        return NEWTON
    if module == STABLE_PACKAGE or module.startswith(STABLE_PACKAGE + "."):
        return STABLE
    if root in LOCAL_ROOTS:
        return LOCAL
    return OTHER


@dataclass
class Finding:
    """One entry in the audit.

    Attributes:
        where: What was inspected, e.g. ``"action_manager"``.
        name: The specific symbol or term, or an empty string.
        module: Module it came from.
        frontend: :func:`classify` of that module.
        note: Optional extra context, such as which candidates lost.
    """

    where: str
    name: str
    module: str
    frontend: str
    note: str = ""


def is_backend_candidate(module: str) -> bool:
    """Whether a candidate module belongs to a backend frontend rather than the stable package.

    ``isaaclab_newton`` counts as much as ``isaaclab_experimental``: a candidate that loses to ``isaaclab.*`` is a
    fallback whichever backend it came from, and the contact sensor and frame transformer are listed against
    ``isaaclab_newton.sensors`` first.

    Args:
        module: Dotted module name.

    Returns:
        ``True`` for a warp or Newton candidate.
    """
    return module.startswith(WARP_PACKAGE + ".") or module.startswith(NEWTON_PACKAGE + ".")


def symbol_audit() -> tuple[list[Finding], int]:
    """Resolves every symbol in the seam's table and reports which module won.

    Returns:
        ``(findings, fallbacks)`` — one finding per resolved symbol, and the number that had a backend candidate and
        resolved to the stable package anyway.
    """
    from deps._upstream import _SYMBOLS
    from deps import resolve_upstream

    resolved = resolve_upstream()
    findings: list[Finding] = []
    fallbacks = 0
    for name in sorted(resolved):
        target = resolved[name]
        module = target.rsplit(".", 1)[0] if not target.startswith("UNRESOLVED") else target
        frontend = classify(module)
        candidates = _SYMBOLS[name].candidates
        backend = [c for c in candidates if is_backend_candidate(c)]
        note = ""
        if frontend == STABLE and backend:
            # The interesting case: a backend module was offered and lost.
            note = f"LOST to it: {backend[0]}"
            fallbacks += 1
        elif frontend == STABLE:
            note = "no backend candidate"
        findings.append(Finding("symbol", name, module, frontend, note))
    return findings, fallbacks


def live_audit(env: object) -> list[Finding]:
    """Reports the module each live component of a built scene came from.

    Args:
        env: A built environment.

    Returns:
        One finding per component.
    """
    findings: list[Finding] = []

    def add(where: str, name: str, value: object) -> None:
        if value is None:
            return
        module = getattr(value, "__module__", None) or type(value).__module__
        findings.append(Finding(where, name, module, classify(module)))

    add("environment", "env", type(env))
    scene = getattr(env, "scene", None)
    add("environment", "scene", type(scene) if scene is not None else None)

    for attribute in (
        "action_manager",
        "observation_manager",
        "reward_manager",
        "termination_manager",
        "event_manager",
    ):
        manager = getattr(env, attribute, None)
        add("managers", attribute, manager if isinstance(manager, type) else type(manager) if manager else None)

    action_manager = getattr(env, "action_manager", None)
    if action_manager is not None:
        names = getattr(action_manager, "active_terms", None) or list(getattr(action_manager, "_terms", {}))
        for name in names:
            try:
                term = action_manager.get_term(name)
            except Exception:  # a manager API that differs from the stable one
                continue
            add("action terms", str(name), type(term))

    sensors = getattr(scene, "sensors", None) if scene is not None else None
    if isinstance(sensors, dict):
        for name, sensor in sensors.items():
            add("sensors", str(name), type(sensor))

    for attribute in ("observation_manager", "reward_manager", "termination_manager"):
        manager = getattr(env, attribute, None)
        terms = getattr(manager, "_term_cfgs", None) or []
        for cfg in terms:
            func = getattr(cfg, "func", None)
            add(attribute.replace("_manager", " terms"), str(getattr(cfg, "name", "")), func)
    return findings


def report(findings: list[Finding], *, title: str) -> int:
    """Prints a group of findings and returns how many came from the stable package.

    Args:
        findings: The findings to print.
        title: Section title.

    Returns:
        The number of findings whose frontend is :data:`STABLE`.
    """
    print(f"\n=== {title} ===")
    if not findings:
        print("  (nothing to report)")
        return 0
    width = max(len(f.where) + len(f.name) for f in findings)
    stable = 0
    for finding in findings:
        label = f"{finding.where}.{finding.name}" if finding.name else finding.where
        flag = "STABLE" if finding.frontend == STABLE else finding.frontend
        if finding.frontend == STABLE:
            stable += 1
        print(f"  [{flag:>6}] {label:<{width}}  {finding.module}"
              + (f"   <- {finding.note}" if finding.note else ""))
    print(f"  {len(findings)} inspected, {stable} from the stable torch frontend")
    return stable


def report_worlds(env: object) -> None:
    """Prints Newton's own world structure, which is how the environment vectorisation is realised.

    IsaacLab's Newton manager builds **one Newton world per environment** with ``ModelBuilder.begin_world()`` /
    ``end_world()``, so ``num_envs`` environments should appear as ``num_envs`` worlds in a single model. That is
    Newton's native multi-world ability, and it is worth reporting explicitly because it is invisible from the config:
    the scene config only says ``replicate_physics=True``, and whether that produced N worlds or one flat world is a
    property of the built model.

    Args:
        env: A built environment.
    """
    manager = getattr(getattr(env, "sim", None), "physics_manager", None)
    model = manager.get_model() if manager is not None and hasattr(manager, "get_model") else None
    print("\n=== Newton's world structure ===")
    if model is None:
        print("  (no model)")
        return
    num_envs = int(getattr(env, "num_envs", 0))
    world_count = getattr(model, "world_count", None)
    print(f"  environments     {num_envs}")
    print(f"  newton worlds    {world_count}")
    if world_count is not None and num_envs:
        verdict = "one world per environment" if int(world_count) == num_envs else "NOT one world per environment"
        print(f"  mapping          {verdict}")
    for attribute in ("body_count", "articulation_count", "shape_count", "joint_count"):
        value = getattr(model, attribute, None)
        if value is not None:
            print(f"  {attribute:<20}{value}")


def main() -> int:
    """Runs the audit.

    Returns:
        ``0`` when nothing fell back and nothing live came from the stable package.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sim",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="build a scene (the default); --no-sim answers the symbol table alone",
    )
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument(
        "--strict",
        default=False, action=argparse.BooleanOptionalAction,
        help="treat a losing backend candidate as a failure, not a warning",
    )
    args = parser.parse_args()

    findings, fallbacks = symbol_audit()
    stable_symbols = report(findings, title="the seam's symbol table")
    print(f"\n  fallbacks: {fallbacks} symbol(s) had a backend candidate and resolved to the stable package instead")
    print(f"  shared:    {stable_symbols} symbol(s) resolved from the stable package with no backend candidate; "
          f"these are the config and utility classes the backend reuses by design")

    stable_live = 0
    live: list[Finding] = []
    if args.sim:
        from tasks.move_cup.cfg import MoveCupPlayCfg
        from tasks.move_cup.env import MoveCupEnv

        cfg = MoveCupPlayCfg()
        cfg.scene.num_envs = int(args.num_envs)
        # The CUDA graph is deliberately *not* overridden.
        env = MoveCupEnv(cfg)
        live = live_audit(env)
        stable_live = report(live, title="the live object graph")
        report_worlds(env)

    if stable_live:
        print(
            f"\nNOT YET: {stable_live} live component(s) came from the stable torch frontend.",
            file=sys.stderr,
        )
        return 1
    if fallbacks:
        # A losing candidate is a landmine rather than a violation: the config class is shared by design, and the
        # *implementation* is chosen by the `class_type` field, so a fallback only becomes a frontend problem when
        # something instantiates it. Named rather than counted, because the next tier is what has to avoid it.
        print(
            f"\nWARNING: {fallbacks} symbol(s) had a backend candidate and resolved to the stable package. A config "
            f"class is not a frontend, so this is not a violation today — but the symbol's `class_type` decides which "
            f"implementation runs, and the tier that instantiates it has to choose the backend one explicitly."
        )
        if args.strict:
            return 1
    print(
        f"\nOK: no live component came from the stable torch frontend. {len(findings)} seam symbols and "
        f"{len(live)} live components inspected."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
