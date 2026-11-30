"""The carriage claims: a pin that says something else already requires it, read back out of the carrier's metadata.

``deps.pins`` declares several packages as carried — installed by whoever requires them rather than on their own — and
what that claim says is the carrier's own metadata, not the table's hope. The half that cannot be read here is proved
by the closure walk in `tests/deps/test_pins.py`.
"""

from __future__ import annotations

import pytest

from deps.checks import Severity, carriage_violations
from deps.facts import RuntimeFacts

from _checks_facts import _report, facts


# --------------------------------------------------------------------------------------------------------------------
# The carriage claims. A pin that says "something else already requires me" is only checked, never installed, and that
# claim is read back out of the carrier's own metadata here. The half that cannot be read -- that the carrier's *extra*
# is the one a root asks for, since pip records the requested extras nowhere -- is proved by the closure walk in
# tests/deps/test_pins.py.
# --------------------------------------------------------------------------------------------------------------------


def test_the_carriage_claims_hold_on_this_box() -> None:
    """Every carried pin is really declared by its carrier, under the extra the table says: measured, not assumed."""
    assert carriage_violations() == (), "a carrier here has stopped declaring what the table says it declares"


def test_the_report_carries_the_carriage_finding_and_finds_none_here(facts: RuntimeFacts) -> None:
    """The key is in the evidence whether or not there is anything in it, so a reader can tell "clean" from "unasked"."""
    consistency = _report(facts).result("OSL-VER-002")
    assert consistency is not None
    assert consistency.evidence["carriage"] == []


def test_a_carriage_claim_the_metadata_refutes_is_a_finding() -> None:
    """The failure path, driven from a doctored reader: what the carrier says is the standard, not what the table hopes.

    This is the claim that would otherwise rot silently. The doctoring is the *real* metadata with one line moved
    behind an extra this framework never asks for, which is exactly what an upstream reorganisation looks like from
    here — and it is only visible because the pin says which extra it expects to be declared under.
    """
    import importlib.metadata as metadata

    def reader(name: str) -> list[str]:
        lines = list(metadata.requires(name) or [])
        if name == "isaaclab_visualizers":
            return [
                line.replace('extra == "all"', 'extra == "some-other-extra"') if line.startswith("rerun-sdk") else line
                for line in lines
            ]
        return lines

    findings = carriage_violations(requires=reader)
    assert len(findings) == 1, findings
    assert "rerun-sdk" in findings[0], findings[0]
    assert "isaaclab_visualizers[all]" in findings[0], "the finding has to name the route that stopped working"
    assert "would never be installed" in findings[0]


def test_a_carrier_that_is_not_installed_is_not_a_carriage_finding() -> None:
    """A missing carrier is OSL-VER-001's finding; reporting it twice would double-count one broken package."""
    import importlib.metadata as metadata

    def reader(name: str) -> list[str]:
        raise metadata.PackageNotFoundError(name)

    assert carriage_violations(requires=reader) == ()


def test_a_carriage_claim_is_a_warning_and_names_the_declaration_as_the_stale_half(facts: RuntimeFacts) -> None:
    """Nothing is broken on the machine, so it warns — and the remedy points at deps/pins.py rather than at pip."""
    import deps.checks as checks_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(checks_module, "carriage_violations", lambda requires=None: ("pyarrow is carried by nobody",))
        consistency = checks_module.verify(facts).result("OSL-VER-002")
    assert consistency is not None
    assert consistency.severity is Severity.WARN, "a stale declaration is not a broken box"
    assert "pyarrow is carried by nobody" in consistency.detail
    assert "deps/pins.py" in consistency.remedy
