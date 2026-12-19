"""Write a reproducible audit of registered default contact PBR inputs."""

import argparse
import json
from pathlib import Path
import re

from sensetwin.envs import registry
from sensetwin.envs.sim2real_bench import all_tasks, legacy_all_tasks


ROOT = Path(__file__).resolve().parents[1]
COVERAGE = Path("docs/sensors/audio/pbr_engine/coverage.md")


def _inventory():
    general = set(registry.TASKS)
    sonic = {key for key in general if key.startswith("SenseTwin-Sonic-")}
    sim = set(all_tasks())
    return {
        "General": general - sonic,
        "Sonic": sonic,
        "Sim": sim,
        "Legacy": set(legacy_all_tasks()) - sim,
    }


def _priorities(suite, expected, document):
    pattern = rf"^\| {suite} \| ([^|]+) \| (.+)$"
    rows = re.findall(pattern, document, re.MULTILINE)
    checks = [
        (key, check.strip())
        for check, entries in rows
        for key in re.findall(r"`([^`]+)`", entries)
    ]
    if sorted(key for key, _ in checks) != sorted(expected):
        raise ValueError(f"{suite} coverage differs from registrations")
    return dict(checks)


def _declarations(cfg):
    bench = getattr(cfg, "benchmark_task", None)
    if bench is None:
        return {"spawned_entities": sorted(
            name for name, item in vars(cfg.scene).items()
            if getattr(item, "spawn", None) is not None
        )}
    return {
        "builder_module": bench.build_entities.__module__,
        "contact_pairs": bench.contact_pairs,
        "synthesis_hint": bench.audio_meta.mechanism,
        "material_hint": bench.audio_meta.material,
    }


def _observability(cfg):
    sensors = cfg.sensors
    contacts = sensors.automatic_contacts
    work = getattr(cfg, "benchmark_contact_work", False)
    return {
        "receivers": [entry.name for entry in sensors.audio_entries()],
        "observed": sensors.audio_observe,
        "automatic_capture": contacts is not None,
        "substeps": work or getattr(contacts, "capture_substeps", False),
        "shape_members": getattr(contacts, "shape_members", {}),
        "body_members": getattr(contacts, "body_members", {}),
    }


def _blockers(inputs):
    if not inputs["observed"]:
        yield "no observed microphone"
    if not inputs["automatic_capture"]:
        yield "no automatic contact stream"
    yield from _contact_gaps(inputs)


def _contact_gaps(inputs):
    if not inputs["substeps"]:
        yield "no substep capture"
    members = set(inputs["body_members"].values())
    if not members.intersection(inputs["shape_members"].values()):
        yield "no shared acoustic member in shape and body maps"


def _bench_checks(document):
    rows = re.findall(
        r"^\| (\w+_\d{2}) \| ([^|]+) \| ([^|]+) \|$",
        document, re.MULTILINE,
    )
    return {key: (gap, evidence) for key, gap, evidence in rows}


def _startup(cfg, key, bench):
    from sensetwin.envs import rigid_audio

    if key in bench:
        gap, evidence = bench[key]
        return dict(source="Sim-26 strict startup", blockers=[gap],
                    required=evidence)
    gaps = rigid_audio.capability_gaps(cfg)
    return dict(source="generic PBR declarations", blockers=gaps)


def _task(key, suite, check, bench):
    cfg = registry.load_cfg(key)()
    inputs = _observability(cfg)
    missing = list(_blockers(inputs))
    return {
        "task_id": key,
        "suite": suite,
        "primary_check": check,
        "check_source": COVERAGE.as_posix(),
        "configuration": type(cfg).__module__ + ":" + type(cfg).__name__,
        "assets": _declarations(cfg),
        "defaults": inputs,
        "default_status": "blocked" if missing else "needs_live_probe",
        "missing": missing,
        "startup": _startup(cfg, key, bench),
        "cpu_fixture": _fixture(key),
        "physical_acceptance": "unverified",
        "episode": "untested",
    }


def _fixture(key):
    return {
        "aud_01_blind_pouring": "tests/envs/test_a01_adapter.py",
        "aud_03_shake_classify_canister": "tests/envs/test_a03_evidence.py",
        "aud_05_bimanual_ukulele_tuning":
            "tests/envs/test_benchmark_strict_audio.py",
        "SenseTwin-Sonic-Slide-v0":
            "tests/sensors/audio/test_rigid_cuboids.py",
    }.get(key)


def manifest():
    """Fail on inventory drift or unreadable configuration."""
    suites = _inventory()
    document = (ROOT / COVERAGE).read_text(encoding="utf-8")
    priorities = {
        suite: _priorities(suite, ids, document)
        for suite, ids in suites.items()
    }
    legacy = sorted(priorities.pop("Legacy"))
    rows = _bench_checks(document)
    bench = {key: rows["_".join(key.split("_")[:2])]
             for key in suites["Sim"]}
    tasks = [
        _task(key, suite, checks[key], bench)
        for suite, checks in priorities.items()
        for key in sorted(checks)
    ]
    ids = [row["task_id"] for row in tasks] + legacy
    if sorted(ids) != sorted(registry.task_ids()):
        raise ValueError("registration overlap or missing task")
    return {"official": tasks, "compatibility_only": legacy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    report = json.dumps(manifest(), indent=2, sort_keys=True)
    output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
