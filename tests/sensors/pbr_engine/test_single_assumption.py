"""The engine carries one acoustic assumption, not one per path.

Every pressure is the same retarded Rayleigh integral of a physical source.
These tests keep the migration honest: a second assumption may exist only
while its stage is pending (``MIGRATION_ALLOWLIST``), and the allowed free
numbers stay measured inputs or the one unit conversion.
"""
from __future__ import annotations

from pathlib import Path

from sensetwin.sensors.audio.pbr_engine.physics.assumption_audit import (
    ALLOWED_INPUTS,
    FORBIDDEN_TOKENS,
    MIGRATION_ALLOWLIST,
    STATISTICAL_SOURCES,
)

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"


def _engine_sources():
    # The audit table names every forbidden token by design; it is the
    # registry, not a second assumption.
    exempt = {"physics/assumption_audit.py"}
    for path in sorted(ENGINE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ENGINE).as_posix()
        if rel in exempt:
            continue
        yield rel, path.read_text(encoding="utf-8")


def _found_assumptions() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for rel, source in _engine_sources():
        for token in FORBIDDEN_TOKENS:
            if token in source:
                found.setdefault(rel, set()).add(token)
    return found


def test_no_second_radiation_assumption_remains():
    assert MIGRATION_ALLOWLIST == {}
    assert _found_assumptions() == {}


def test_every_forbidden_token_states_why_it_is_a_second_assumption():
    for token, reason in FORBIDDEN_TOKENS.items():
        assert token and reason.strip(), token


def test_statistical_sources_are_registered_not_forbidden():
    assert set(STATISTICAL_SOURCES) == {
        "fluid_shear", "fluid_bubble", "pore_jet",
        "granular_bed", "soft_fracture",
    }
    for key, entry in STATISTICAL_SOURCES.items():
        assert entry["reason"].strip(), key
        path = ENGINE / entry["file"]
        assert path.is_file(), key
        assert entry["token"] in path.read_text(encoding="utf-8"), key
        assert entry["token"] not in FORBIDDEN_TOKENS, key


def test_allowed_inputs_are_measured_data_or_the_one_conversion():
    for name, (role, reason) in ALLOWED_INPUTS.items():
        assert name and role.strip() and reason.strip(), name
    roles = {role for role, _ in ALLOWED_INPUTS.values()}
    assert roles == {
        "unit conversion",
        "physical time constant",
        "simulation input",
        "measured material data",
        "measured source spectrum",
        "measured input",
        "statistical source amplitude",
    }


def test_the_one_unit_conversion_is_the_only_microphone_gain():
    named = {
        name for name, (role, _) in ALLOWED_INPUTS.items()
        if role == "unit conversion"
    }
    assert named == {"GLOBAL_MIC_GAIN"}
