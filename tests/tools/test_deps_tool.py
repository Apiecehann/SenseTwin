"""The dependency tool's command line: what it reports, what it refuses, and what it writes.

`tools/deps.py` is the user-facing half of Module 01 — "check, and auto-install if anything is missing" — so this file
pins the parts a person depends on: the flags, the exit codes, the two brakes (`--check` and `--plan`), and the JSON a
script can read. The checks themselves are `tests/deps/test_checks.py`'s; what is tested here is that the tool wires
them to a console and a status code.

Every call below is `--check` or `--plan`, so nothing in this suite installs anything: it runs inside the environment
it validates, and a suite that repairs its own environment can only report on the environment it just changed.
`--shallow` is used where the feature probe is not the subject, because the seam's own resolution is what makes the
report cost a few seconds rather than none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from deps.checks import CODES  # noqa: E402
from tools.deps import EXIT_FAILED, EXIT_OK, asset_root_from, main, parser  # noqa: E402


def test_the_parser_takes_the_contract() -> None:
    """The flags are the interface, so they are asserted rather than assumed by the tool's own tests."""
    parsed = parser().parse_args([])
    assert parsed.check is False and parsed.plan is False and parsed.upgrade is False
    assert parsed.roots is False
    assert parsed.vision_tier == "rgbd"
    assert parsed.view is None and parsed.vram is None
    assert parsed.renderers is None, "`auto` is the default, and it is spelled as the question it is"
    assert parser().parse_args(["--check", "--shallow", "--json", "x.json"]).json == "x.json"
    assert parser().parse_args(["--roots"]).roots is True
    assert parser().parse_args(["--renderers", "isaac_sim"]).renderers == ("isaac_sim",)
    assert parser().parse_args(["--renderers", "none"]).renderers == ()
    assert parser().parse_args(["--renderers", "all"]).renderers == ("ovrtx", "isaac_sim")


def test_roots_prints_the_minimal_set_and_the_commands_for_it(capsys: pytest.CaptureFixture[str]) -> None:
    """`--roots` answers "what do I install on a machine that has nothing", read out of the table.

    Five properties are asserted. The list is **minimal**, so what is carried is reported as arriving rather than
    as named. The **extras travel with the name**, because `isaaclab_newton` has no requirements outside `all`. The
    commands are **grouped by index set and environment**, because Torch uses its own wheel index and native
    model converters use a separate interpreter. Each installer invocation preserves both boundaries. The **app is printed as a route instead of a
    command**, because there is no command for it — it is a release a person downloads and points a variable at, and
    this framework installing its bundle is the one thing the declaration's own reason measures as impossible. And the
    rendering **paths** are named beside the pins, because which of them a machine installs is a choice rather than a
    requirement (``docs/01-dependencies`` §11).
    """
    from deps.pins import application_note, carried_pins, declared_paths, pin_for, roots

    assert main(["--roots"]) == EXIT_OK
    printed = capsys.readouterr().out
    assert f"{len(roots())} roots" in printed
    assert f"the other {len(carried_pins())} pins" in printed
    for pin in roots():
        assert pin.dist in printed
    for pin in carried_pins():
        assert pin.dist in printed, "a carried pin is still reported, as arriving rather than as named"
    assert "[all]" in printed
    assert "--torch-backend cu128" in printed, (
        "the declaration's floor line, because --roots reads the declaration and probes no machine"
    )
    assert "--index-url https://download.pytorch.org/" not in printed, (
        "uv binds Torch to its backend while generic transitive dependencies remain on PyPI"
    )
    assert "Source acquisition and build metadata are supplied by tools/deps.py" in printed, (
        "source prerequisites point to the installer instead of an unreviewed upstream clone"
    )
    assert "git clone" not in printed
    assert application_note(pin_for("isaacsim")) in printed, (
        "the app's route, in place of a command no installer can run"
    )
    assert "--extra-index-url https://pypi.nvidia.com" in printed, (
        "the ovrtx pair's step states the vendor's index: PyPI's ovrtx is a stub whose build downloads the real wheel, "
        "and measured, that build fails on this box's driver and takes the whole step with it"
    )
    for path in declared_paths():
        assert path in printed, "a reader who never named a path should learn that one exists"
    from deps.converter_env import environment_python, environment_root

    commands = [line.strip() for line in printed.splitlines() if "pip install --python" in line]
    assert len(commands) == 4, (
        "main default/NVIDIA/Torch groups plus the separate default-index converter environment"
    )
    converter = [line for line in commands if str(environment_python()) in line]
    assert len(converter) == 1, "both converters share exactly one isolated installer invocation"
    assert all(name in converter[0] for name in ("urdf-usd-converter", "mujoco-usd-converter", "usd-exchange"))
    assert "--excludes" not in converter[0], "Exchange must remain installed in its worker"
    main_commands = [line for line in commands if line not in converter]
    assert all("--excludes" in line for line in main_commands), "every simulation group excludes the second USD provider"
    creation = [line.strip() for line in printed.splitlines() if " venv --python " in line]
    assert len(creation) == 1 and str(environment_root()) in creation[0]
    assert printed.index(creation[0]) < printed.index(converter[0]), "the converter environment is created first"


def test_roots_does_not_need_a_machine_to_read_the_declaration(capsys: pytest.CaptureFixture[str]) -> None:
    """The declaration is data, so the list is the same on a box with nothing installed — nothing is probed for it."""
    import tools.deps as deps_tool

    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("--roots probed the machine, which reading the declaration must not need")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(deps_tool, "probe", refuse)
        assert main(["--roots"]) == EXIT_OK
    assert "roots" in capsys.readouterr().out


def test_the_codes_are_listed_without_probing_anything(capsys: pytest.CaptureFixture[str]) -> None:
    """`--codes` is the contract and nothing else: no import of the stack, no GPU, no time."""
    assert main(["--codes"]) == EXIT_OK
    printed = capsys.readouterr().out
    for code, meaning in CODES.items():
        assert code in printed and meaning.split(" or ")[0][:20] in printed


def test_a_check_reports_the_verdict_and_returns_a_status(capsys: pytest.CaptureFixture[str]) -> None:
    """The report goes to stdout and the exit code is the summary, which is what a script reads."""
    code = main(["--check", "--shallow"])
    printed = capsys.readouterr().out
    assert code in (EXIT_OK, EXIT_FAILED)
    assert "OSL-VER-001" in printed
    assert "checks passed" in printed
    assert "install" not in printed.split("checks passed")[-1], "a check-only run must not print a plan it did not run"
    assert code == EXIT_OK, "this box has every declared dependency installed"


def test_json_writes_the_session_and_says_where(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A CI job wants the report as data; the file is written and its path is announced.

    The payload distinguishes the *contract* from what was measured: `codes` is all eight, `evaluated` is the four a
    shallow probe can judge, and a script that reads only the first would think the device had been checked.
    """
    target = tmp_path / "reports" / "deps.json"
    assert main(["--check", "--shallow", "--json", str(target)]) == EXIT_OK
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["codes"] == list(CODES)
    assert payload["counts"]["evaluated"] == len(payload["evaluated"]) == 4
    assert payload["facts"]["python"]
    assert payload["capabilities"]
    assert [result["code"] for result in payload["results"]] == payload["evaluated"]
    assert f"wrote {target}" in capsys.readouterr().out


def test_plan_prints_the_commands_and_runs_none(capsys: pytest.CaptureFixture[str]) -> None:
    """The brake that also shows the work: on this box the plan is empty, and that is what it prints.

    The count is asserted as a *shape* rather than a number: what it counts is the pins the chosen rendering paths
    judge, and the default choice is the machine's own answer (``docs/01-dependencies`` §11). Which paths that answer
    names is asserted where it is deterministic, against a stated ``paths=`` — a box that begins neither path prints
    the same sentence with two other words in it, and a test that hard-codes this one's would fail there.
    """
    assert main(["--plan"]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "nothing to install" in printed
    assert "pins checked" in printed, "a plan that looked at nothing and a plan that found nothing are different"


def test_the_rendering_path_flag_reaches_the_plan(capsys: pytest.CaptureFixture[str]) -> None:
    """The choice is the flag: an unchosen path is neither planned for nor reported as a missing package.

    The app-backed path's half is the one that changed shape: choosing it names a *route* rather than planning an
    install, so the plan is empty of steps and carries the reason on its own record rather than in a printed skip line
    (an empty plan prints none). What must never appear is a uv line for it — measured, that resolution uninstalls 41
    of this environment's packages (`deps.pins.application_note`).
    """
    assert main(["--plan", "--renderers", "none"]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "rendering paths: none; not chosen: ovrtx, isaac_sim" in printed
    assert "isaacsim[" not in printed, "an unchosen path contributes no requirement, and no complaint about one"

    assert main(["--plan", "--renderers", "isaac_sim"]) == EXIT_OK
    planned = capsys.readouterr().out
    assert "nothing to install" in planned
    assert "isaacsim[" not in planned, "the app is not a package this plan installs"
    assert "pip install" not in planned, "and it names no index, because nothing is fetched for it"


def test_a_rendering_path_nobody_declares_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    """Argparse's refusal and not the checker's: a typo in the invocation is not a finding about the machine."""
    with pytest.raises(SystemExit) as refusal:
        main(["--check", "--renderers", "physx"])
    assert refusal.value.code == 2
    assert "unknown rendering path 'physx'" in capsys.readouterr().err


def test_the_vision_tier_flag_accepts_the_declared_rungs_and_nothing_else() -> None:
    """`--vision-tier` is an argparse `choices` list, so the refusal happens before any check runs.

    That is the right place for it: the ladder is data in ``deps.facts``, and a CLI that silently accepted
    ``rgbd-segmentation`` would hand a profile to ``OSL-VER-005`` that the run could never render. Asserted through the
    flag *and* through the parser, because the two could disagree.
    """
    from deps.facts import VISION_TIERS

    for tier in VISION_TIERS:
        assert parser().parse_args(["--vision-tier", tier]).vision_tier == tier
    with pytest.raises(SystemExit) as refusal:
        main(["--check", "--shallow", "--vision-tier", "rgbd-segmentation"])
    assert refusal.value.code == 2, "an unknown rung is a usage error, not a finding"


def test_a_vram_budget_is_compared_and_a_huge_one_only_warns(capsys: pytest.CaptureFixture[str]) -> None:
    """A budget over what is free is a warning, so the run may still start — and the code is the same one.

    Deliberately *not* `--shallow`: the budget is compared against the device, and a probe that did not look at the
    device does not evaluate `008` at all.
    """
    assert main(["--check", "--vram", "9999999"]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "OSL-VER-008" in printed
    assert "WARN" in printed


def test_the_asset_root_is_resolved_the_way_module_03_resolves_it(tmp_path: Path) -> None:
    """`--root` wins, then `$OSL_ASSETS`, then the repository's own — one rule, resolved here and handed to the seam."""
    named = parser().parse_args(["--root", str(tmp_path)])
    assert asset_root_from(named) == tmp_path

    from_env = parser().parse_args([])
    monkeypatched = {"OSL_ASSETS": str(tmp_path / "from-env")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("os.environ", monkeypatched)
        assert asset_root_from(from_env) == tmp_path / "from-env"

    from assets.cache import REPO_ROOT

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("os.environ", {})
        resolved = asset_root_from(parser().parse_args([]))
        assert resolved in (None, REPO_ROOT / "assets")


def test_the_scope_is_a_comma_separated_list_or_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    """`--dists` is how a user names the package they know they broke; an empty value is not 'everything'."""
    assert main(["--plan", "--dists", "h5py,pyarrow"]) == EXIT_OK
    assert "nothing to install" in capsys.readouterr().out
    assert main(["--plan", "--dists", ""]) == EXIT_OK
