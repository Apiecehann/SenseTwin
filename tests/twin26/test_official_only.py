"""Official experiments fail closed. A checkout or a valid tensor file alone is insufficient."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from sensetwin.learning.twin26 import official
from sensetwin.learning.twin26.registry import TWIN26_POLICIES


def test_no_in_process_or_surrogate_can_enter_official_training(tmp_path):
    from sensetwin.learning.twin26 import Twin26TrainConfig, train_twin26_policy

    for pid, desc in TWIN26_POLICIES.items():
        if desc.execution_tier == "in_process":
            cfg = Twin26TrainConfig(pid, "absent.h5", str(tmp_path / pid), device="cpu")
            assert cfg.experiment_mode == "official"
            with pytest.raises(
                RuntimeError, match="in-process implementation is debug only"
            ):
                train_twin26_policy(cfg)
            assert not Path(cfg.out_dir).exists()
    with pytest.raises(ValueError, match="require real execution"):
        Twin26TrainConfig(
            "fastwam", "x", "x", device="cpu", external_mode="smoke_surrogate"
        )
    with pytest.raises(ValueError, match="experiment_mode"):
        Twin26TrainConfig("act", "x", "x", device="cpu", experiment_mode="other")


def test_scheduler_blocks_before_dispatch_and_uses_distinct_debug_fingerprints(
    tmp_path,
):
    from sensetwin.learning.twin26.scheduler import Twin26DAGScheduler

    suite = official.LOCK_PATH.parent / "main_table1_16gpus.json"
    live = Twin26DAGScheduler(suite, run_root=tmp_path / "runs")
    debug = Twin26DAGScheduler(
        suite, run_root=tmp_path / "runs", experiment_mode="debug"
    )
    assert "act" in live.plan_summary()["official_blockers"]
    with pytest.raises(RuntimeError, match="blocked before dispatch"):
        live.execute()
    assert not live.run_root.exists()
    for stage in ("train", "eval"):
        a = next(j for j in live.jobs if j.stage == stage)
        b = next(j for j in debug.jobs if j.stage == stage)
        assert a.spec_sha256() != b.spec_sha256()
        assert b.params["experiment_mode"] == "debug"


def test_legacy_boolean_never_authorizes_evaluation_or_publication(tmp_path):
    import torch
    from sensetwin.learning.twin26.checkpoints import load_twin26_checkpoint
    from sensetwin.learning.twin26.scheduler import export_icml_markdown_tables

    path = tmp_path / "old.pt"
    torch.save({"policy_id": "act", "publication_eligible": True}, path)
    with pytest.raises(RuntimeError, match="legacy checkpoint"):
        load_twin26_checkpoint(path, require_official=True)
    fake = {
        "schema_version": "twin26.eval_report.v2",
        "policy_id": "fastwam",
        "task_id": "demo",
        "mode": "full_episode",
        "publication_eligible": True,
        "experiment_mode": "official",
        "execution_backend": "external_real",
        "eval_backend": "live_benchmark_env",
        "results_by_intervention": {
            "clean": {"success_rate": 1, "mean_progress_score": 1}
        },
    }
    (tmp_path / "eval_fake.json").write_text(json.dumps(fake))
    assert "fastwam" not in export_icml_markdown_tables(tmp_path)
    assert "fastwam" in export_icml_markdown_tables(
        tmp_path, include_non_publication=True
    )


@pytest.fixture
def reviewed_fixture(tmp_path, monkeypatch):
    """An isolated Git fixture exercises the positive path without registering any test method."""
    spec = official.EXTERNAL_FOUNDATION_SPECS["fastwam"]
    repo = tmp_path / spec.repo_dir_name
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    git("init", "-q")
    git("remote", "add", "origin", "https://example.invalid/reviewed.git")
    (repo / "train.py").write_text(
        "import sys, pathlib, numpy as np\n"
        "assert pathlib.Path(sys.argv[1]).read_bytes() == b'fixture-release'\n"
        "np.savez(pathlib.Path(sys.argv[3]) / 'trained.npz', model=np.ones(2048))\n"
    )
    (repo / "model.py").write_text("class FixtureModel: pass\n")
    git("add", "train.py", "model.py")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Test source",
    )
    rev = git("rev-parse", "HEAD")
    release = tmp_path / "release.pt"
    release.write_bytes(b"fixture-release")
    recipe = {
        "entrypoint": "train.py",
        "args": ["{official_weights}", "{export_manifest}", "{output_checkpoint_dir}"],
        "model_file": "model.py",
        "model_class": "FixtureModel",
        "checkpoint_numel": {"8": 2048},
        "inference_params": {"8": 2048},
    }
    lock = {
        "repositories": [
            {
                "name": repo.name,
                "commit": rev,
                "url": git("remote", "get-url", "origin"),
                "policies": ["fastwam"],
            }
        ],
        "official_releases": {
            "fastwam": {
                "model_id": spec.hf_model_id,
                "revision": "f" * 40,
                "file": release.name,
                "sha256": official.file_sha256(release),
            }
        },
        "official_recipes": {"fastwam": recipe},
    }
    lock_path = tmp_path / "test.lock.json"
    lock_path.write_text(json.dumps(lock))
    monkeypatch.setattr(official, "LOCK_PATH", lock_path)
    monkeypatch.setitem(
        official.EXTERNAL_FOUNDATION_SPECS,
        "fastwam",
        replace(spec, pinned_commit=rev[:7], required_files=("train.py", "model.py")),
    )
    monkeypatch.setenv("SENSETWIN_THIRD_PARTY", str(tmp_path))
    monkeypatch.setenv("SENSETWIN_OFFICIAL_WEIGHTS_FASTWAM", str(release))
    monkeypatch.setenv(spec.env_var_python, sys.executable)
    monkeypatch.delenv("SENSETWIN_UPSTREAM_CMD_FASTWAM", raising=False)
    return repo, release


def test_official_preflight_rejects_dirty_code_changed_weights_and_commands(
    reviewed_fixture, monkeypatch
):
    repo, release = reviewed_fixture
    assert official.require_official("fastwam")["weights_verified"]
    with pytest.raises(RuntimeError, match="source lock changed"):
        official.require_official("fastwam", expected_lock="0" * 64)
    monkeypatch.setenv("SENSETWIN_UPSTREAM_CMD_FASTWAM", "echo stub")
    with pytest.raises(RuntimeError, match="custom training commands"):
        official.require_official("fastwam")
    monkeypatch.delenv("SENSETWIN_UPSTREAM_CMD_FASTWAM")
    release.write_bytes(b"replacement")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        official.require_official("fastwam")
    release.write_bytes(b"fixture-release")
    (repo / "model.py").write_text("class TinyAlternative: pass")
    with pytest.raises(RuntimeError, match="modified"):
        official.require_official("fastwam")


def test_reviewed_invocation_and_provenance_are_bound_to_method_and_artifacts(
    tmp_path, reviewed_fixture, monkeypatch
):
    from sensetwin.learning.twin26.external_bridges import execute_upstream_worker_train
    from sensetwin.learning.twin26.scheduler import export_icml_markdown_tables

    repo, _ = reviewed_fixture
    export = tmp_path / "export.json"
    export.write_text(
        json.dumps({"action_dim": 8, "dataset_sha256": "c" * 64, "task_id": "demo"})
    )
    job = {
        "experiment_mode": "official",
        "policy_id": "fastwam",
        "repo_path": str(repo),
        "lock_sha256": official.lock_digest("fastwam"),
        "export_manifest": str(export),
        "train_seed": 0,
        "output_checkpoint_dir": str(tmp_path / "weights"),
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    result = execute_upstream_worker_train(path)
    proof = result["official_evidence"]
    assert official.verified_evidence("fastwam", proof)
    _exercise_checkpoint(tmp_path, monkeypatch, result)
    assert not official.verified_evidence("fastwam_idm", proof)
    for field, value in (
        ("checkpoint_numel", 128),
        ("commit", "0" * 40),
        ("release", {}),
        ("lock_sha256", "0" * 64),
        ("action_dim", 14),
        ("inference_params", 128),
    ):
        assert not official.verified_evidence("fastwam", {**proof, field: value})
    report = {
        "schema_version": "twin26.eval_report.v2",
        "task_id": "demo",
        "policy_id": "fastwam",
        "train_seed": 0,
        "publication_eligible": True,
        "experiment_mode": "official",
        "official_evidence": proof,
        "execution_backend": "external_real",
        "eval_backend": "live_benchmark_env",
        "mode": "full_episode",
        "results_by_intervention": {
            "clean": {"success_rate": 0.7, "mean_progress_score": 0.8}
        },
    }
    assert official.official_report(report)
    for field, value in (
        ("task_id", "other"),
        ("train_seed", 1),
        ("experiment_mode", "debug"),
        ("execution_backend", "surrogate"),
        ("eval_backend", "synthetic"),
    ):
        assert not official.official_report({**report, field: value})
    (tmp_path / "eval_verified.json").write_text(json.dumps(report))
    assert "fastwam" in export_icml_markdown_tables(tmp_path)


def _exercise_checkpoint(tmp_path, monkeypatch, result):
    import torch
    from sensetwin.learning.twin26 import checkpoints

    proof = result["official_evidence"]

    class Worker:
        def reset(self, *, expected_weights_sha256, seed):
            assert expected_weights_sha256 == proof["bundle_sha256"]
            return {"official_lock_sha256": proof["lock_sha256"]}

        def close(self):
            pass

    monkeypatch.setenv("SENSETWIN_WORKER_ENDPOINT_FASTWAM", "localhost:1")
    monkeypatch.setattr(
        checkpoints, "FoundationWorkerClient", lambda *args, **kwargs: Worker()
    )
    path = tmp_path / "deploy.pt"
    payload = {
        "policy_id": "fastwam",
        "execution_backend": "external_real",
        "experiment_mode": "official",
        "publication_eligible": True,
        "official_evidence": proof,
        "upstream_weights_manifest": result["weights_manifest"],
        "train_config": {"train_seed": 0, "experiment_mode": "official"},
        "external_job": {"output_checkpoint_dir": str(tmp_path / "weights")},
        "dataset_manifest": {
            "dataset_sha256": "c" * 64,
            "action_dim": 8,
            "task_id": "demo",
            "robot_mode": "franka_robotiq",
        },
    }
    torch.save(payload, path)
    adapter, loaded = checkpoints.load_twin26_checkpoint(path, require_official=True)
    assert loaded["publication_eligible"] and adapter.official_evidence == proof
    adapter.close()
    payload["train_config"]["train_seed"] = 1
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="legacy checkpoint"):
        checkpoints.load_twin26_checkpoint(path, require_official=True)


def test_worker_with_only_weight_digest_cannot_pass_official_handshake():
    from sensetwin.learning.twin26.foundations.worker import RemoteWorkerPolicyModule

    class DigestOnly:
        def reset(self, **kwargs):
            return {"loaded_weights_sha256": kwargs["expected_weights_sha256"]}

    with pytest.raises(RuntimeError, match="official implementation proof"):
        RemoteWorkerPolicyModule(
            DigestOnly(), expected_weights_sha256="1" * 64, expected_lock="2" * 64
        )


def test_debug_cannot_overwrite_formal_or_historical_runs(tmp_path):
    from sensetwin.learning.twin26 import Twin26TrainConfig, train_twin26_policy

    path = tmp_path / "train_summary.json"
    for record in ({}, {"experiment_mode": "official"}):
        path.write_text(json.dumps(record))
        config = Twin26TrainConfig(
            "act", "missing.h5", str(tmp_path), device="cpu", experiment_mode="debug"
        )
        with pytest.raises(RuntimeError, match="separate output directory"):
            train_twin26_policy(config)
        assert json.loads(path.read_text()) == record


def test_cli_modes_and_old_cli_flags_cannot_demote_an_official_run():
    from scripts.twin26 import build_parser

    args = build_parser().parse_args(
        [
            "train",
            "--policy",
            "act",
            "--dataset",
            "missing.h5",
            "--out",
            "unused",
            "--hidden-dim",
            "32",
        ]
    )
    assert args.experiment_mode == "official"
    with pytest.raises(ValueError, match="debug only"):
        args.func(args)
    args = build_parser().parse_args(
        ["eval", "--checkpoint", "missing.pt", "--synthetic-env"]
    )
    with pytest.raises(ValueError, match="experiment-mode debug"):
        args.func(args)


def test_inference_checks_real_class_path_and_parameter_count(
    reviewed_fixture, monkeypatch
):
    import importlib.util
    from types import SimpleNamespace
    from sensetwin.learning.twin26.foundations.worker import _official_worker_lock

    repo, _ = reviewed_fixture
    spec = importlib.util.spec_from_file_location("fixture_upstream", repo / "model.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    model = module.FixtureModel()
    model.parameters = lambda: [SimpleNamespace(numel=lambda: 2048)]
    assert _official_worker_lock("fastwam", model, 8) == official.lock_digest("fastwam")
    model.parameters = lambda: [SimpleNamespace(numel=lambda: 128)]
    with pytest.raises(RuntimeError, match="differs"):
        _official_worker_lock("fastwam", model, 8)
    with pytest.raises(RuntimeError, match="differs"):
        _official_worker_lock("fastwam", SimpleNamespace(), 8)
