"""Resolve task metadata and validate suite configurations."""

from __future__ import annotations

import json
from typing import Any, Mapping

from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    ResolutionContractError,
    TimingContractError,
)
from sensetwin.learning.twin26.official import MODES
from sensetwin.learning.twin26.registry import TWIN26_POLICIES
from sensetwin.learning.twin26.sensor_history import CAUSAL_INTERVENTIONS
from sensetwin.paths import CONFIGS_DIR


def _load_canonical_task_table() -> dict[str, dict[str, Any]]:
    from sensetwin.envs.sim2real_bench.catalog import load_native_tasks

    return load_native_tasks()


def _load_canonical_eval_protocol() -> dict[str, Any]:
    path = CONFIGS_DIR / "twin26" / "eval_protocol.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def validate_suite_config(suite_doc: Mapping[str, Any]) -> None:
    proto = suite_doc.get("protocol", {})
    if proto.get("val_fraction", 0) != 0:
        raise ValueError("Twin26 uses all demonstrations for training. Set val_fraction=0.")
    mode = proto.get("experiment_mode", "official")
    if mode not in MODES:
        raise ValueError(f"Unknown experiment mode {mode!r}")
    if mode == "official" and proto.get("external_mode", "real") != "real":
        raise ValueError("Official suites require real upstream execution")
    res_hw = proto.get("image_resolution_hw", [MIN_RESOLUTION_PX, MIN_RESOLUTION_PX])
    tac_hw = proto.get("tactile_resolution_hw", [MIN_RESOLUTION_PX, MIN_RESOLUTION_PX])
    if min(int(res_hw[0]), int(res_hw[1])) < MIN_RESOLUTION_PX:
        raise ResolutionContractError(
            f"Suite image_resolution_hw {res_hw} violates Twin26 >=224x224 minimum resolution law"
        )
    if min(int(tac_hw[0]), int(tac_hw[1])) < MIN_RESOLUTION_PX:
        raise ResolutionContractError(
            f"Suite tactile_resolution_hw {tac_hw} violates Twin26 >=224x224 minimum resolution law"
        )

    chunk = int(proto.get("chunk_size", CANONICAL_CHUNK_SIZE))
    exec_steps = int(proto.get("execute_steps", CANONICAL_EXECUTE_STEPS))
    hz = int(proto.get("control_hz", CANONICAL_CONTROL_HZ))
    if (chunk, exec_steps, hz) != (CANONICAL_CHUNK_SIZE, CANONICAL_EXECUTE_STEPS, CANONICAL_CONTROL_HZ):
        if not bool(proto.get("allow_timing_ablation", False)):
            raise TimingContractError(
                f"Suite timing ({chunk}, {exec_steps}, {hz}Hz) violates Twin26 canonical (8, 4, 30Hz) contract"
            )

    tasks = suite_doc.get("tasks", [])
    policies = suite_doc.get("policies", [])
    if not tasks:
        raise ValueError("Suite JSON declares no tasks")
    if not policies:
        raise ValueError("Suite JSON declares no policies")

    if mode == "official":
        unknown = set(tasks) - set(_load_canonical_task_table())
        if unknown:
            raise ValueError(f"Unknown current Twin26 tasks {sorted(unknown)}")

    unknown_policies = [p for p in policies if p not in TWIN26_POLICIES]
    if unknown_policies:
        raise KeyError(f"Suite references unknown Twin26 policies: {unknown_policies}")

    for intv in suite_doc.get("causal_interventions", []):
        if intv not in CAUSAL_INTERVENTIONS:
            raise ValueError(f"Suite references unknown causal intervention {intv!r}")
