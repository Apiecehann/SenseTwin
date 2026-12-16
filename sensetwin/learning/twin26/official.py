"""Twin26 official runs require a reviewed upstream invocation and a pinned release.

The source inventory also describes debug ports. Only official_recipes authorizes
execution. A model name, a staged checkout or a loadable tensor alone cannot qualify.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from sensetwin.learning.twin26.foundations.registry import (
    EXTERNAL_FOUNDATION_SPECS,
    resolve_third_party_root,
)
from sensetwin.learning.twin26.registry import TWIN26_POLICIES
from sensetwin.paths import CONFIGS_DIR

LOCK_PATH = CONFIGS_DIR / "twin26" / "sources.lock.json"
MODES = ("official", "debug")


@lru_cache(maxsize=1)
def _read_lock(path: Path, mtime_ns: int) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def policy_lock(policy_id: str) -> dict[str, Any]:
    lock = _read_lock(LOCK_PATH, LOCK_PATH.stat().st_mtime_ns)
    sources = [r for r in lock["repositories"] if policy_id in r["policies"]]
    return {
        "policy_id": policy_id,
        "source": sources[0] if len(sources) == 1 else {},
        "release": lock["official_releases"].get(policy_id, {}),
        "recipe": lock["official_recipes"].get(policy_id, {}),
    }


def lock_digest(policy_id: str) -> str:
    data = json.dumps(policy_lock(policy_id), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hex(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None
    )


def _tracked(repo: Path, filename: str) -> bool:
    path = (repo / filename).resolve()
    if not path.is_relative_to(repo.resolve()) or not path.is_file():
        return False
    return (
        subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--error-unmatch", "--", filename],
            capture_output=True,
        ).returncode
        == 0
    )


def check_source(source: dict[str, Any], repo: Path) -> bool:
    """Require an independent clean checkout with a full SHA and the expected origin."""
    if not (repo / ".git").exists() or not _hex(source.get("commit"), 40):
        return False

    def git(*args: str) -> str:
        return (
            subprocess.check_output(
                ["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )

    try:
        return (
            git("remote", "get-url", "origin") == source["url"]
            and git("rev-parse", "HEAD") == source["commit"]
            and not git("status", "--porcelain", "--untracked-files=normal")
        )
    except (OSError, subprocess.CalledProcessError):
        return False


def blockers(policy_id: str) -> list[str]:
    """Portable checks for plan, dispatch and report export, including on a login node."""
    if policy_id not in TWIN26_POLICIES:
        return ["unregistered policy"]
    if TWIN26_POLICIES[policy_id].external_spec_id is None:
        return ["in-process implementation is debug only"]
    lock = policy_lock(policy_id)
    source, release, recipe = lock["source"], lock["release"], lock["recipe"]
    spec = EXTERNAL_FOUNDATION_SPECS[policy_id]
    errors = []
    if (
        source.get("name") != spec.repo_dir_name
        or not _hex(source.get("commit"), 40)
        or not source["commit"].startswith(spec.pinned_commit)
    ):
        errors.append("unverified official source")
    if (
        release.get("model_id") != spec.hf_model_id
        or not _hex(release.get("revision"), 40)
        or not release.get("file")
        or not _hex(release.get("sha256"), 64)
    ):
        errors.append("missing pinned official weights")
    args = recipe.get("args", [])
    required = ("{official_weights}", "{export_manifest}", "{output_checkpoint_dir}")
    counts = recipe.get("checkpoint_numel", {})
    params = recipe.get("inference_params", {})
    if (
        not recipe.get("entrypoint")
        or not recipe.get("model_file")
        or not recipe.get("model_class")
        or not isinstance(args, list)
        or not all(isinstance(s, str) for s in args)
        or not all(any(key in arg for arg in args) for key in required)
        or not isinstance(counts, dict)
        or not isinstance(params, dict)
        or not counts
        or set(counts) != set(params)
        or not set(counts) <= {"8", "14"}
        or not all(
            type(n) is int and n > 0 for n in (*counts.values(), *params.values())
        )
    ):
        errors.append("missing reviewed training and inference recipe")
    return errors


def audit_policy(policy_id: str) -> dict[str, Any]:
    """Check source and weight bytes on the actual execution host."""
    lock = policy_lock(policy_id)
    src, release, recipe = lock["source"], lock["release"], lock["recipe"]
    errors = blockers(policy_id)
    repo = resolve_third_party_root() / src.get("name", "")
    source_ok = bool(src) and check_source(src, repo)
    if src and not source_ok:
        errors.append(
            "checkout missing, modified or different from origin and revision"
        )
    var = f"SENSETWIN_OFFICIAL_WEIGHTS_{policy_id.upper()}"
    weight = Path(os.environ.get(var, ""))
    weights_ok = (
        bool(release)
        and weight.is_file()
        and file_sha256(weight) == release.get("sha256")
    )
    if release and not weights_ok:
        errors.append(f"{var} missing or SHA-256 mismatch")
    if (
        recipe
        and source_ok
        and not all(
            _tracked(repo, recipe.get(k, "")) for k in ("entrypoint", "model_file")
        )
    ):
        errors.append("training or model file outside the official checkout")
    spec = EXTERNAL_FOUNDATION_SPECS.get(policy_id)
    if spec and not Path(os.environ.get(spec.env_var_python, "")).is_file():
        errors.append(f"{spec.env_var_python} missing")
    if os.environ.get(f"SENSETWIN_UPSTREAM_CMD_{policy_id.upper()}"):
        errors.append("custom training commands are debug only")
    return {
        "policy_id": policy_id,
        "official_ready": not errors,
        "blockers": errors,
        "repo_path": str(repo.resolve()) if src else None,
        "source_verified": source_ok,
        "source_url": src.get("url"),
        "pinned_commit": src.get("commit"),
        "execution_tier": TWIN26_POLICIES[policy_id].execution_tier,
        "approved_action_dims": sorted(recipe.get("inference_params", {})),
        "release": release,
        "weights_verified": weights_ok,
        "official_weights": str(weight.resolve()) if weights_ok else None,
        "lock_sha256": lock_digest(policy_id),
    }


def require_official(
    policy_id: str, *, expected_lock: str | None = None
) -> dict[str, Any]:
    if expected_lock is not None and lock_digest(policy_id) != expected_lock:
        raise RuntimeError(f"Official source lock changed for {policy_id}")
    errors = blockers(policy_id)
    if not errors:
        audit = audit_policy(policy_id)
        if audit["official_ready"]:
            return audit
        errors = audit["blockers"]
    raise RuntimeError(
        f"{policy_id} blocked in official mode ({', '.join(errors)}). "
        "Use --experiment-mode debug only for non-publication runs."
    )


def verified_evidence(policy_id: str, evidence: Any) -> bool:
    """Reject legacy flags, other methods, released-file substitutions and tiny test outputs."""
    if not isinstance(evidence, dict) or blockers(policy_id):
        return False
    lock = policy_lock(policy_id)
    dim = str(evidence.get("action_dim"))
    expected = lock["recipe"]["checkpoint_numel"].get(dim)
    return (
        isinstance(expected, int)
        and expected > 0
        and evidence.get("checkpoint_numel") == expected
        and evidence.get("policy_id") == policy_id
        and evidence.get("lock_sha256") == lock_digest(policy_id)
        and evidence.get("commit") == lock["source"]["commit"]
        and evidence.get("release") == lock["release"]
        and evidence.get("model_class") == lock["recipe"]["model_class"]
        and evidence.get("inference_params") == lock["recipe"]["inference_params"][dim]
        and isinstance(evidence.get("train_seed"), int)
        and isinstance(evidence.get("task_id"), str)
        and bool(evidence["task_id"])
        and _hex(evidence.get("bundle_sha256"), 64)
        and _hex(evidence.get("dataset_sha256"), 64)
    )


def official_report(doc: dict[str, Any]) -> bool:
    return (
        doc.get("schema_version") == "twin26.eval_report.v2"
        and doc.get("publication_eligible") is True
        and doc.get("experiment_mode") == "official"
        and doc.get("eval_backend") == "live_benchmark_env"
        and doc.get("execution_backend") == "external_real"
        and verified_evidence(str(doc.get("policy_id")), doc.get("official_evidence"))
        and doc["official_evidence"]["train_seed"] == doc.get("train_seed")
        and doc["official_evidence"]["task_id"] == doc.get("task_id")
    )
