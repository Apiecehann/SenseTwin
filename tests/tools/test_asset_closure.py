"""The closure check's verdict, and the flag that decides what a render-only warning is worth.

`tools/asset_closure.py` classifies every dependency it walks as `local`, `remote`, `outside` or `UNRESOLVED`, and the
point of the tool is the exit code: a physics or geometry dependency missing from the cache fails the set, a render-only
one (`OmniPBR.mdl`, which needs an MDL resolver this stack does not have) does not. `--strict` is documented to turn
the second into the first — `docs/03-assets` §4 and the flag's own help both say so.

It did not. The escalation was folded into `check` as ``warnings + problems``, which inflated the *warning* count and
left `problems` at zero, so a set whose only trouble was render-only printed `OK` and exited 0 under `--strict`. The
counts are now what they say they are — `check` returns ``(problems, warnings)`` and `main` decides the verdict — and
this file pins that, together with the `pxr` guard, which is what keeps `--help` answerable on a machine that cannot run
the check.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tools import asset_closure


def _stub_check(problems: int, warnings: int) -> Callable[..., tuple[int, int]]:
    """Returns a stand-in for the dependency walk, so the verdict is tested without an asset cache."""

    def check(spec: Any, root: Any = None) -> tuple[int, int]:
        return problems, warnings

    return check


def test_the_parser_takes_set_names_and_the_strict_flag() -> None:
    """The sets are positional and `--strict` is a flag: that is the tool's whole command line."""
    default = asset_closure.parser().parse_args([])
    assert default.sets == [] and default.strict is False
    strict = asset_closure.parser().parse_args(["cups", "franka", "--strict"])
    assert strict.sets == ["cups", "franka"] and strict.strict is True


def test_a_render_only_warning_is_not_a_failure_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A set the stack can still simulate passes: the omission is reported, not fatal."""
    monkeypatch.setattr(asset_closure, "check", _stub_check(0, 3))
    assert asset_closure.main(["cups"]) == 0
    assert "OK" in capsys.readouterr().out


def test_strict_makes_a_render_only_warning_a_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What `docs/03-assets` §4 and the flag's help promise, and what the tool did not do."""
    monkeypatch.setattr(asset_closure, "check", _stub_check(0, 3))
    assert asset_closure.main(["--strict", "cups"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_missing_usd_layer_fails_without_any_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one class that breaks the simulator fails the set on its own."""
    monkeypatch.setattr(asset_closure, "check", _stub_check(1, 0))
    assert asset_closure.main(["cups"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_without_pxr_a_check_exits_three_and_the_usage_still_answers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`pxr` is this tool's own dev dependency: no check without it, but the flags are still readable."""
    monkeypatch.setattr(asset_closure, "Usd", None)
    called: list[object] = []
    monkeypatch.setattr(asset_closure, "check", lambda spec, root=None: called.append(spec) or (0, 0))
    assert asset_closure.main(["cups"]) == 3
    assert called == [], "the check ran without pxr"
    assert "pxr" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exit_info:
        asset_closure.main(["--help"])
    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out
