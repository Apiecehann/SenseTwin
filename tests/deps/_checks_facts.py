"""The synthetic facts every failure path in this directory builds from, and the one probe they all start at.

`tests/deps/test_checks.py` and the files beside it are one subject split by what it judges, so the rewrites they all
perform on the deep probe live here rather than being restated in each file: a distribution made absent, one version
rewritten, and the report that verifies them against the real profile and the default choice of rendering paths. The
fixture is here rather than in a conftest so that only the files that read the box pay for it.
"""

from __future__ import annotations

import dataclasses

import pytest

from deps.checks import VerifyReport, verify
from deps.facts import RuntimeFacts, probe


@pytest.fixture(scope="module")
def facts() -> RuntimeFacts:
    """The deep probe, taken once for the whole file."""
    return probe()


def _without(facts: RuntimeFacts, *dists: str) -> RuntimeFacts:
    """Returns the facts with the named distributions replaced by an absent one."""
    replaced = dict(facts.distributions)
    for dist in dists:
        entry = replaced[dist]
        replaced[dist] = dataclasses.replace(entry, installed=False, importable=False, version=None, features={})
    return dataclasses.replace(facts, distributions=replaced)


def _without_app(facts: RuntimeFacts) -> RuntimeFacts:
    """Returns the facts of a machine that has the ``isaac_sim`` path's app nowhere.

    Both halves, because this box has one: the distribution entry is emptied the way :func:`_without` does it, and the
    release the environment names is taken away as well — an application pin is present when *either* route answers
    (``deps.pins.Pin.app``), so staging one of them would not stage the absence this is for.
    """
    return dataclasses.replace(_without(facts, "isaacsim"), app_root="")


def _versioned(facts: RuntimeFacts, dist: str, version: str) -> RuntimeFacts:
    """Returns the facts with one distribution's version rewritten."""
    replaced = dict(facts.distributions)
    replaced[dist] = dataclasses.replace(replaced[dist], version=version)
    return dataclasses.replace(facts, distributions=replaced)


def _report(facts: RuntimeFacts, **kwargs: object) -> VerifyReport:
    """Verifies synthetic facts against the real profile defaults and the default choice of rendering paths.

    The default is deliberate rather than lazy: it is ``paths=None``, which asks the facts which paths this machine
    has begun, so every test below is about the check and not about a path. The paths' own behaviour has tests of its
    own in ``tests/deps/test_checks_paths.py``.
    """
    return verify(facts, **kwargs)  # type: ignore[arg-type]
