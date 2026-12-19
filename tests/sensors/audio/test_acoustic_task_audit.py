"""Verify scope, provenance and limits of default task evidence."""

from collections import Counter
import json

import pytest

from scripts import audit_acoustic_tasks as audit


def test_manifest():
    report = json.loads(json.dumps(audit.manifest()))
    tasks = report["official"]
    counts = Counter(row["suite"] for row in tasks)
    assert counts == {"General": 18, "Sonic": 26, "Sim": 26}
    assert len(report["compatibility_only"]) == 25
    startup = {row["task_id"]: row["startup"] for row in tasks}
    ready = [key for key, check in startup.items() if not check["blockers"]]
    assert ready == ["SenseTwin-Sonic-Collide-v0"]
    scrape = startup["aud_04_spatula_scrape"]
    assert scrape["blockers"] == ["Quarantined"]
    assert "solver points" in startup["aud_03_shake_classify_canister"][
        "required"
    ]
    for row in tasks:
        _check_row(row)


def _check_row(row):
    assert row["physical_acceptance"] == "unverified"
    if row["cpu_fixture"]:
        assert (audit.ROOT / row["cpu_fixture"]).is_file()
    assert row["episode"] == "untested"
    assert row["primary_check"]
    assert row["configuration"]
    assert row["check_source"] == audit.COVERAGE.as_posix()
    assert row["assets"]
    expected = "blocked" if row["missing"] else "needs_live_probe"
    assert row["default_status"] == expected
    assert row["missing"] == list(audit._blockers(row["defaults"]))


def test_duplicate_priority_fails():
    document = "| Suite | Contact | `key`, `key` |"
    with pytest.raises(ValueError, match="coverage differs"):
        audit._priorities("Suite", {"key"}, document)


def test_contact_observability():
    inputs = dict(
        observed=("left",),
        automatic_capture=True,
        substeps=True,
        body_members={"object": "solid"},
        shape_members={"box": "solid"},
    )
    assert not list(audit._blockers(inputs))
    inputs.update(observed=(), substeps=False, automatic_capture=False)
    inputs["shape_members"] = {"box": "other"}
    assert list(audit._blockers(inputs)) == [
        "no observed microphone",
        "no automatic contact stream",
        "no substep capture",
        "no shared acoustic member in shape and body maps",
    ]
