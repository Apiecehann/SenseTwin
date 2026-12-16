"""Boundary checks for the experiment catalog, training protocol and public imports."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from sensetwin.envs.sim2real_bench.catalog import (
    TASKS_PATH,
    catalog_with_references,
    infer_track_from_task_id,
    load_native_tasks,
    native_task_code,
)
from sensetwin.paths import REPO_ROOT


def test_catalog_agrees_with_both_identifier_forms() -> None:
    rows = catalog_with_references()
    assert Counter(row["track"] for row in rows) == {"geometric": 8, "tactile": 8, "acoustic": 5, "omni": 5}
    assert len({row["task_id"] for row in rows}) == len({row["code"] for row in rows}) == 26
    for row in rows:
        assert native_task_code(row["task_id"]) == row["code"]
        assert infer_track_from_task_id(row["code"]) == row["track"]
    lookup = {row["code"]: row for row in rows}
    assert lookup["A04"]["task_id"] == "aud_04_spatula_scrape"
    assert "磨" in lookup["A04"]["reference"]["name"]
    assert lookup["O03"]["embodiment"] == "franka_robotiq"
    assert "双臂" in lookup["O03"]["reference"]["rig"]
    assert lookup["O03"]["reference"]["native_equivalence"] == "unverified"


def test_catalog_rejects_duplicate_slots(tmp_path: Path) -> None:
    doc = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    doc["tracks"]["geometric"][1] = doc["tracks"]["geometric"][0]
    invalid = tmp_path / "tasks.json"
    invalid.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_native_tasks(invalid)


@pytest.mark.parametrize("command", [("list-tasks", "--json"), ("list-policies",), ("--help",)])
def test_navigation_requires_only_standard_library(command: tuple[str, ...], tmp_path: Path) -> None:
    # -S excludes all site packages. Running outside the checkout also tests path resolution.
    output = subprocess.check_output(
        [sys.executable, "-B", "-X", "utf8", "-S", str(REPO_ROOT / "scripts/twin26.py"), *command],
        cwd=tmp_path, encoding="utf-8",
    )
    if command[0] == "list-tasks":
        assert json.loads(output) == catalog_with_references()
    else:
        assert "Twin26" in output


def test_existing_imports_keep_object_identity() -> None:
    from sensetwin.learning import twin26
    from sensetwin.learning.twin26 import (
        checkpoints,
        data_manifest,
        dataset_protocol,
        evaluator,
        specialist_policies as policies,
        trainer,
    )
    from sensetwin.learning.twin26.evaluation import environments, physics
    from sensetwin.learning.twin26.policies import audio, geometry, tactile

    assert twin26.TaskPhysicsMonitor is evaluator.TaskPhysicsMonitor is physics.TaskPhysicsMonitor
    assert evaluator.LiveBenchmarkEnvAdapter is environments.LiveBenchmarkEnvAdapter
    assert trainer.save_twin26_checkpoint is checkpoints.save_twin26_checkpoint
    assert dataset_protocol.verify_twin26_dataset is data_manifest.verify_twin26_dataset
    assert policies.Twin26RDPPolicy is tactile.Twin26RDPPolicy
    assert policies.Twin26ManiWAVPolicy is audio.Twin26ManiWAVPolicy
    assert policies.Twin26iDP3Policy is geometry.Twin26iDP3Policy
    assert all(getattr(twin26, name) is not None for name in twin26.__all__)


def test_legacy_logging_alias_cannot_create_a_holdout() -> None:
    from sensetwin.learning.twin26 import Twin26TrainConfig
    from sensetwin.learning.twin26.suite_config import validate_suite_config

    cfg = Twin26TrainConfig("act", "train.h5", "run", device="cpu", val_every_steps=8)
    assert cfg.log_every_steps == 8
    assert not any(k.startswith("val_") for k in asdict(cfg))
    with pytest.raises(ValueError, match="all demonstrations"):
        Twin26TrainConfig("act", "train.h5", "run", device="cpu", val_fraction=0.2)
    with pytest.raises(ValueError, match="all demonstrations"):
        validate_suite_config({"protocol": {"val_fraction": 0.2}})


def test_new_training_protocol_invalidates_legacy_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sensetwin.learning.twin26 import scheduler

    tid = next(iter(load_native_tasks()))
    monkeypatch.setattr(scheduler, "_load_canonical_task_table", load_native_tasks)
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"tasks": [tid], "policies": ["act"], "protocol": {"train_seeds": [0]}}))
    jobs = scheduler.Twin26DAGScheduler(suite, run_root=tmp_path / "runs").jobs
    train = next(job for job in jobs if job.stage == "train")
    assert train.params["checkpoint_selection"] == "final_ema"
    for job in jobs:
        if job.stage in ("verify", "train"):
            assert job.params["training_data"] == "all_demonstrations"
            legacy_params = {k: v for k, v in job.params.items() if k not in ("training_data", "checkpoint_selection")}
            assert replace(job, params=legacy_params).spec_sha256() != job.spec_sha256()
        if job.stage in ("eval", "intervene"):
            assert job.params["upstream_train_spec_sha256"] == train.spec_sha256()
