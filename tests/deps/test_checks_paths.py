"""The rendering paths (§11): the pins a check judges are the ones this machine chose, and the report says which.

The choice is the machine's — ``paths=None`` asks the facts which paths this box has begun — so neither path's
packages are a finding until a path is named, and an app-backed path whose release is not on the machine is the case
staged here.
"""

from __future__ import annotations

import pytest

from deps.checks import Severity, verify
from deps.facts import RuntimeFacts
from deps.pins import (
    APP_ENV,
    NVIDIA_INDEX,
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    pins_for_paths,
)

from _checks_facts import _without_app, facts


# --------------------------------------------------------------------------------------------------------------------
# The rendering paths (§11): the pins a check judges are the ones this machine chose, and the report says which.
# --------------------------------------------------------------------------------------------------------------------


def test_a_rendering_path_nobody_chose_is_not_a_finding(facts: RuntimeFacts) -> None:
    """The whole point of the pair: an unsatisfied package on the *other* path is not a missing dependency.

    ``--renderers none`` is the machine that renders with the Warp tracer alone, so neither path's packages are judged
    and neither absence is a finding. Naming one judges its pins — and an **app**-backed path whose release is not on
    the machine is the case staged below, because this box has one and the rule is not a fact about this box
    (``docs/01-dependencies`` §11).
    """
    neither = verify(facts, paths=())
    assert neither.ok, str(neither)
    assert neither.paths == () and neither.paths_not_chosen == (PATH_OVRTX, PATH_ISAAC_SIM)
    assert "isaacsim" not in neither.result("OSL-VER-001").detail

    chosen = verify(_without_app(facts), paths=(PATH_ISAAC_SIM,))
    assert chosen.paths == (PATH_ISAAC_SIM,) and chosen.paths_not_chosen == (PATH_OVRTX,)
    result = chosen.result("OSL-VER-001")
    assert result is not None and result.severity is Severity.FAIL, "a chosen path's pins are stack packages"
    assert f"isaacsim (stack): no release is named by {APP_ENV}" in result.detail
    assert not chosen.ok


def test_the_remedy_for_the_app_is_a_route_and_not_a_command(facts: RuntimeFacts) -> None:
    """A remedy that cannot be installed is not a remedy: an application is downloaded and pointed at.

    The pin's own wheel line is deliberately **not** what a reader is handed. Measured: resolving
    ``isaacsim[all,extscache]==6.0.1.0`` against this environment wants 149 packages and uninstalls 41 of them,
    replacing the cu132 ``torch`` with PyPI's default wheel — so pasting that line costs the stack the app is for, and
    the route is what the plan skips on and ``--roots`` prints as well (`deps.pins.application_note`).
    """
    result = verify(_without_app(facts), paths=(PATH_ISAAC_SIM,)).result("OSL-VER-001")
    assert result is not None
    assert f"point {APP_ENV} at it" in result.remedy
    assert "standalone Isaac Sim release" in result.remedy
    assert "pip install" not in result.remedy, "the app is not a package this environment installs"
    assert NVIDIA_INDEX not in result.remedy and "isaacsim[" not in result.remedy


def test_choosing_neither_path_judges_neither_and_says_so(facts: RuntimeFacts) -> None:
    """A machine that renders with the Warp tracer alone is a supported machine, not an unconfigured one.

    The judged set is ``001``'s and ``002``'s alike: one choice, and the two checks are handed the same pins, which is
    what the evidence counts below record.
    """
    report = verify(facts, paths=())
    assert report.ok
    assert report.paths == ()
    assert report.paths_not_chosen == (PATH_OVRTX, PATH_ISAAC_SIM)
    assert report.result("OSL-VER-001").title.startswith(f"all {len(pins_for_paths(()))} dependencies")
    assert report.result("OSL-VER-002").evidence["checked"] == len(pins_for_paths(()))
    assert "rendering paths judged: none" in str(report)
    assert "not chosen: ovrtx, isaac_sim" in str(report)
    payload = report.to_dict()
    assert payload["paths"] == {"judged": [], "not_chosen": ["ovrtx", "isaac_sim"]}


def test_a_path_nobody_declares_is_refused_before_anything_is_judged(facts: RuntimeFacts) -> None:
    """A typo in the choice is a refusal with the vocabulary, not a check that silently judges nothing."""
    with pytest.raises(ValueError, match="unknown rendering path 'physx'"):
        verify(facts, paths=("physx",))
    with pytest.raises(ValueError, match="unknown rendering path 'physx'"):
        verify(facts, paths=(PATH_OVRTX, "physx"))
