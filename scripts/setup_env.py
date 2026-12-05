"""Check the dependencies, install what is missing, and say what was found.

    python tools/deps.py                  # check, install whatever is missing, check again
    python tools/deps.py --check           # report only, change nothing
    python tools/deps.py --plan            # print the commands that would run, run none of them
    python tools/deps.py --upgrade         # also bring every pin to the newest version its range allows
    python tools/deps.py --strict          # warnings are failures, which is what CI wants
    python tools/deps.py --shallow         # metadata only: no stack import, no feature probe
    python tools/deps.py --renderers ovrtx # the rendering path to install for (auto, none, all, or the names)
    python tools/deps.py --roots           # the minimal set: name these, and every other pin arrives with them
    python tools/deps.py --json runs/deps.json

The default is the contract: **check, and auto-install if anything is missing.** ``--check`` is the brake for a machine
where nothing may be changed, and ``--plan`` is the brake that also shows the work.

**Which rendering path this machine installs for is a choice and not a guess**, because the two are alternatives: one
is Omniverse RTX as a library, the other is Isaac Sim itself, and both are ~2 GB of runtime that a run drawing with the
Warp tracer never touches. ``--renderers auto`` — the default — judges every path the machine has already begun and
installs for none of them; ``none`` judges neither; ``all`` insists on both; and a name insists on one, which is the
answer for a box that wants a path it does not have yet. A path nobody chose contributes no failure and no install,
however unsatisfied its packages are (``docs/01-dependencies`` §11).

Two things about the output are deliberate. The report is written for a person *and* for a tool — ``--json`` writes the
whole session, and the exit code is the summary: ``0`` nothing failed, ``1`` a failure remains, ``2`` an install was
attempted and failed. And the streams are switched to UTF-8 before anything is printed, because this box's console
encoding is GBK and a report full of dashes would otherwise end a healthy run with a ``UnicodeEncodeError``
(``visualization.viewer.ensure_utf8_streams`` is where that was measured).

The tool is the only place that resolves the asset cache root, and it does so through :mod:`assets.cache`, which owns
that rule. The seam itself is handed the root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensetwin.sim.install.checks import CODES
from sensetwin.sim.install.facts import VISION_TIERS, probe
from sensetwin.sim.install.installer import UV, plan_install, uv_available, uv_executable
from sensetwin.sim.install.pins import declared_paths, paths_from, pins_of_path, shell_quote
from sensetwin.sim.install.session import RuntimeDepsCfg, boot
from sensetwin.sim.install.session_process import check_fresh
from sensetwin.sim.install.install_policy import machine_pin, source_blockers
from sensetwin.sim.install.pins import pins_for_paths, torch_cuda_line
from sensetwin.sim.install.source_install import plan_sources, acquire_sources, source_build_environment

#: The viewer names, repeated here **only** for the case this tool exists for.
#:
#: The checker is the one entry point that has to run on a machine where the stack is not installed — that is what it is
#: for — and `visualization` imports numpy and Pillow on the way in (`visualization.reproject`, `visualization.software`)
#: and torch behind them (`hardware.kinematics`). Measured on a fresh environment: `python tools/deps.py` died with
#: `No module named 'numpy'`, and with numpy and Pillow added, on `torch` — the tool that installs the dependencies
#: imported them first. `sensetwin.sim.visualizers.VIEWER_TYPES` is the canonical list; this copy exists only for the
#: case where the stack is not importable, and a test asserts that importing this module imports none of the stack.
_FALLBACK_VIEWER_TYPES: tuple[str, ...] = ("newton", "rerun", "viser")


def viewer_types() -> tuple[str, ...]:
    """Name the viewers without importing the stack this entry point installs."""
    return _FALLBACK_VIEWER_TYPES


def utf8_streams() -> None:
    """Use UTF-8 console output without importing simulation dependencies."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


EXIT_OK = 0
EXIT_FAILED = 1
EXIT_INSTALL_FAILED = 2
EXIT_USAGE = 3


def asset_root_from(args: argparse.Namespace) -> Path | None:
    """Returns the asset cache root the run would use, or ``None`` when the caller named none.

    ``--root`` wins, then ``$OSL_ASSETS``, then the repository's own ``assets`` — the same three steps
    :mod:`assets.cache` applies. Resolved here rather than in the seam because the cache root is Module 03's rule and
    the seam is handed the answer.

    Args:
        args: The parsed arguments.

    Returns:
        The root, or ``None`` when nothing on this machine has said where the cache lives.
    """
    if args.root:
        return Path(args.root)
    import os

    from_env = os.environ.get("OSL_ASSETS")
    if from_env:
        return Path(from_env)
    from sensetwin.assets.cache import REPO_ROOT

    default = REPO_ROOT / "assets"
    return default if default.is_dir() else None


def renderers(value: str) -> tuple[str, ...] | None:
    """Returns the rendering paths a `--renderers` value names, as argparse wants it parsed.

    The refusal is argparse's rather than this tool's, so a typo costs a usage message before anything is probed:
    a path name the declaration does not carry is a mistake in the invocation, not a finding about the machine.
    """
    try:
        return paths_from(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parser() -> argparse.ArgumentParser:
    """Returns the argument parser, so a test can assert the flags it accepts."""
    made = argparse.ArgumentParser(
        description="Check the framework's dependencies against the declaration in deps/pins.py.",
        epilog="exit codes: 0 nothing failed, 1 a failure remains, 2 an install was attempted and failed.",
    )
    made.add_argument(
        "--check",
        default=False, action=argparse.BooleanOptionalAction,
        help="report only: never download sources or install packages. The default installs what is missing",
    )
    made.add_argument(
        "--plan", default=False, action=argparse.BooleanOptionalAction, help="print source acquisition and package commands without downloading or installing"
    )
    made.add_argument(
        "--upgrade",
        default=False, action=argparse.BooleanOptionalAction,
        help="bring every pin to the newest version its range allows",
    )
    made.add_argument("--strict", default=False, action=argparse.BooleanOptionalAction, help="treat every warning as a failure")
    made.add_argument(
        "--shallow", default=False, action=argparse.BooleanOptionalAction, help="metadata only: no stack import, no feature probe"
    )
    made.add_argument(
        "--renderers",
        type=renderers,
        default=paths_from("auto"),
        metavar="PATHS",
        help=(
            "the rendering paths to judge and install for: a comma-separated list of "
            f"{', '.join(declared_paths())}, or auto (every path this machine has begun), none, or all. "
            "A path not chosen is neither checked nor installed (default: auto)"
        ),
    )
    made.add_argument("--constraints", default="", help="exact simulation package versions (default: none)")
    made.add_argument("--converter-constraints", default="", help="exact converter package versions (default: none)")
    made.add_argument("--json", default=None, help="write the whole session to this file as JSON")
    made.add_argument("--root", default=None, help="the asset cache root to judge (default: $OSL_ASSETS, then ./assets)")
    made.add_argument("--dists", default=None, help="comma-separated distributions to restrict the plan to")
    made.add_argument(
        "--vision-tier",
        default="rgbd",
        choices=tuple(VISION_TIERS),
        help="what the cameras are asked for",
    )
    made.add_argument("--view", default=None, help=f"a viewer the run selects, one of {', '.join(viewer_types())}")
    made.add_argument("--vram", type=float, default=None, metavar="MIB", help="what the run wants of the device [MiB]")
    made.add_argument("--codes", action="store_true", help="list the OSL-VER codes this tool can report and exit")
    made.add_argument(
        "--roots",
        action="store_true",
        help="list the minimal set of requirements this framework names itself, and exit",
    )
    return made


def _print_roots() -> int:
    """Prints what has to be named on a machine that has nothing, and what arrives behind it.

    This is the answer to "what do I install", read out of the table rather than restated, so it cannot drift from
    what the checks and the installer use. The split it prints is a claim, not a comment: ``--check`` audits every
    carriage against the carrier's own metadata, and the suite proves the roots' closure covers every pin.
    """
    from sensetwin.sim.install.pins import application_note, carried_pins, index_arguments, install_argument, pin_index, roots

    named = tuple(machine_pin(pin, None) for pin in roots())
    carried = carried_pins()
    print(f"{len(named)} roots: name these, and the other {len(carried)} pins arrive with them\n")

    groups: dict[tuple[str, str, str], list[list[str]]] = {}
    for pin in named:
        if pin.app:
            # An application is not a command: it is a release a person downloads and points a variable at, so this
            # prints the route where the other roots print a requirement, and it joins no index set. The same rule the
            # plan skips on (`deps.installer.plan_install`) and the remedy a report prints — a machine is never told to
            # install an application, and never told two different things about where to get one.
            print(f"  {pin.dist:<24} {pin.tier.value:<11} {pin.path or '-':<11} not installed by any command:")
            print(f"  {'':<24} {'':<11} {'':<11} {application_note(pin)}")
            continue
        parts = install_argument(pin)
        print(f"  {pin.dist:<24} {pin.tier.value:<11} {pin.path or '-':<11} {' '.join(parts)}")
        if pin.editable:
            print("  Source acquisition and build metadata are supplied by tools/deps.py; see README.md.")
        # The declaration's index, asked through the one function the plan and a printed remedy also ask: this tool
        # probes nothing, so a machine's own answer for `torch` is not available here and `None` is what says so.
        groups.setdefault((pin_index(pin, None), pin.extra_index, pin.environment), []).append(parts)

    print("\ncarried, so never installed under their own name:")
    for pin in carried:
        route = f"{pin.carried}[{pin.carried_extra}]" if pin.carried_extra else pin.carried
        print(f"  {pin.dist:<24} {pin.tier.value:<11} {pin.path or '-':<11} {route}")

    print("\nthe rendering paths, which are a choice rather than a requirement:")
    for path in declared_paths():
        print(f"  {path:<24} {', '.join(pin.dist for pin in pins_of_path(path))}")
    print("  a path is judged only when it is chosen (--renderers), and its packages are then required:\n"
          "  auto judges the paths this machine has begun, none judges neither, all judges both")

    print(f"\nthe roots, in one {UV} command per index set and environment:")
    from sensetwin.sim.install.installer_steps import InstallStep
    from sensetwin.sim.install.pins import pin_for
    for index, extra_index, environment in sorted(groups, key=lambda key: (bool(key[0]), key)):
        arguments = [part for parts in groups[(index, extra_index, environment)] for part in parts]
        if environment:
            creation = InstallStep(arguments=(), dists=(), environment=environment, operation="venv")
            print("  " + " ".join(shell_quote(part) for part in creation.command()))
            arguments.extend(("packaging", pin_for("usd-exchange").floor_name))
        step = InstallStep(
            arguments=tuple(arguments), dists=(), index=index, extra_index=extra_index,
            environment=environment,
            torch_backend="" if environment else torch_cuda_line(None),
            overrides="" if environment else str(Path(__file__).resolve().parents[1] / "sensetwin/sim/install/overrides.txt"),
            excludes="" if environment else str(Path(__file__).resolve().parents[1] / "sensetwin/sim/install/excludes.txt"),
        )
        print("  " + " ".join(shell_quote(part) for part in step.command()))
    return EXIT_OK


def _install_output(stream: str, text: str) -> None:
    """Forward installer output immediately, including progress without a newline."""
    target = sys.stderr if stream == "stderr" else sys.stdout
    target.write(text)
    target.flush()


def main(argv: list[str] | None = None) -> int:
    """Checks the dependencies, and installs what is missing unless asked not to.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        ``0`` when nothing failed, ``1`` when a failure remains, ``2`` when an install was attempted and failed,
        ``3`` for a usage error.
    """
    utf8_streams()
    args = parser().parse_args(argv)

    if args.codes:
        for code, meaning in CODES.items():
            print(f"{code}  {meaning}")
        return EXIT_OK

    if args.roots:
        return _print_roots()

    from sensetwin.sim.install.constraints import read_constraints, constrain_plan, check_constraints
    try:
        for path in (args.constraints, args.converter_constraints):
            if path:
                read_constraints(path)
    except (OSError, ValueError) as exc:
        print(f"[deps] {exc}", file=sys.stderr)
        return 3

    wants_install = not args.check and not args.plan
    cfg = RuntimeDepsCfg(
        deep=not args.shallow,
        strict=bool(args.strict),
        install=wants_install,
        publish=False,
        upgrade=bool(args.upgrade),
        install_constraints=args.constraints, converter_constraints=args.converter_constraints,
        asset_root=asset_root_from(args),
        vision_tier=args.vision_tier,
        renderers=args.renderers,
        visualizers=(args.view,) if args.view else (),
        vram_mib=args.vram,
    )

    chosen = args.renderers
    if chosen is None:
        chosen = probe(deep=False).present_paths()
    wanted = _dists(args) if not args.check else None
    pins = tuple(pin for pin in pins_for_paths(chosen) if wanted is None or pin.dist in wanted)
    sources = plan_sources(pins)
    print(sources, flush=True)
    interactive = wants_install and sys.stderr.isatty() and os.environ.get("TERM") != "dumb"

    if args.plan:
        facts = probe(deep=cfg.deep)
        # A source action will provide these package directories before uv runs.
        # This projection is only for displaying the subsequent package plan.
        pending = {pin.dist for pin in pins if any(
            pin.editable == source.path or pin.editable.startswith(source.path + "/")
            for source in sources.missing
        )}
        projected = replace(facts, distributions={
            name: replace(entry, editable_present=True) if name in pending else entry
            for name, entry in facts.distributions.items()
        })
        available, description = uv_available()
        if not available:
            print(f"[deps] {UV} is not usable here ({description}); the plan's first step installs it", file=sys.stderr)
        print(constrain_plan(plan_install(projected, upgrade=cfg.upgrade, dists=_dists(args), paths=cfg.renderers),
                             args.constraints, args.converter_constraints))
        blockers = sources.blockers + source_blockers(tuple(pin for pin in pins if pin.dist not in pending))
        if blockers:
            return _source_failure(args, blockers, "source-plan", EXIT_FAILED)
        print("[deps] Plan only: no sources downloaded and no packages installed.")
        return EXIT_OK

    if wants_install:
        if sources.blockers:
            return _source_failure(args, sources.blockers, "source-preflight", EXIT_FAILED)
        try:
            acquire_sources(sources, on_output=_install_output, interactive=interactive)
        except KeyboardInterrupt:
            print("\n[deps] Interrupted during source acquisition.", file=sys.stderr, flush=True)
            return 130
        except (RuntimeError, OSError) as exc:
            return _source_failure(args, (str(exc),), "source-acquisition", EXIT_INSTALL_FAILED)
        blockers = source_blockers(pins)
        if blockers:
            return _source_failure(args, blockers, "source-metadata", EXIT_FAILED)

    print("[deps] Checking dependencies...", file=sys.stderr, flush=True)
    try:
        with source_build_environment(sources):
            session = boot(
                cfg, on_output=_install_output if wants_install else None,
                recheck=check_fresh, dists=tuple(_dists(args)) if _dists(args) else None,
                interactive=interactive,
            )
    except KeyboardInterrupt:
        print("\n[deps] Interrupted; the installer has been stopped.", file=sys.stderr, flush=True)
        return 130
    except RuntimeError as exc:
        print(f"[deps] Verification failed: {exc}", file=sys.stderr, flush=True)
        return EXIT_FAILED

    print(session)
    source_errors = sources.blockers
    if args.check and sources.missing:
        source_errors += tuple(f"{source.path}: source is missing; run the installer to acquire it."
                               for source in sources.missing)
    for error in source_errors:
        print(f"[deps] {error}", file=sys.stderr)
    constraint_errors = []
    try:
        if args.constraints:
            constraint_errors += check_constraints(args.constraints, sys.executable)
        if args.converter_constraints:
            from sensetwin.sim.install.converter_env import environment_python
            constraint_errors += check_constraints(args.converter_constraints, environment_python())
    except (OSError, ValueError, RuntimeError) as exc:
        constraint_errors.append(str(exc))
    for error in constraint_errors:
        print(f"[deps] version constraint: {error}", file=sys.stderr)
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = session.to_dict()
        payload["sources"] = {
            "revisions": {source.name: source.revision for source in sources.sources},
            "errors": list(source_errors),
        }
        payload["constraints"] = {"simulation": args.constraints, "converter": args.converter_constraints,
                                  "errors": constraint_errors}
        payload["ok"] = session.ok and not source_errors and not constraint_errors
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[deps] wrote {target}")

    if session.outcome is not None and not session.outcome.ok:
        return EXIT_INSTALL_FAILED
    return EXIT_OK if session.ok and not source_errors and not constraint_errors else EXIT_FAILED


def _source_failure(args, blockers, phase, status):
    """Report one failed source stage consistently to the terminal and JSON."""
    from sensetwin.sim.install.constraints import check_constraints
    for blocker in blockers:
        print(f"[deps] {blocker}", file=sys.stderr)
    print("[deps] No packages were changed.", file=sys.stderr)
    constraint_errors = []
    try:
        if args.constraints:
            constraint_errors += check_constraints(args.constraints, sys.executable)
        if args.converter_constraints:
            from sensetwin.sim.install.converter_env import environment_python
            constraint_errors += check_constraints(args.converter_constraints, environment_python())
    except (OSError, ValueError, RuntimeError) as exc:
        constraint_errors.append(str(exc))
    for error in constraint_errors:
        print(f"[deps] version constraint: {error}", file=sys.stderr)
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"ok": False, "phase": phase, "blockers": blockers}, indent=2) + "\n",
                          encoding="utf-8")
    return status


def _dists(args: argparse.Namespace) -> list[str] | None:
    """Returns the distributions ``--dists`` named, or ``None``."""
    if not args.dists:
        return None
    return [name.strip() for name in args.dists.split(",") if name.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
