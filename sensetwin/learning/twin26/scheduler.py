"""Twin26 16-GPU Dual-Pool DAG Orchestrator (`8x RTX PRO 5000 48GB` + `8x RTX 4090 24GB`).

Fixes all Round-3 adversarial audit items:
- `CUDA_VISIBLE_DEVICES=<slot>` + `--device cuda:0` across `train`, `eval`, and `intervene`.
- Explicit SSH remote command wrapping for non-localhost slots (refusing silent localhost collapse).
- Compiles per-task `handoff_step` & `max_steps` from `tasks_twin26.json` and `start_seed=10000` / `episodes=50` from `eval_protocol.json`.
- Exclusive atomic `os.O_CREAT | os.O_EXCL` lockfiles, `job_spec_sha256` + artifact existence verification in `is_job_done`, and separate `synthetic` state namespace.
- Publication table exporter rejects `publication_eligible == False` (`surrogate` / `synthetic`) by default and deduplicates `(task_id, policy_id, mode, intervention, train_seed)`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Mapping

import numpy as np

from sensetwin.learning.twin26.adapter import TWIN26_POLICIES
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    ResolutionContractError,
    TimingContractError,
)
from sensetwin.learning.twin26.event_memory import CAUSAL_INTERVENTIONS
from sensetwin.paths import CONFIGS_DIR, REPO_ROOT


@dataclass(frozen=True, slots=True)
class GPUSlot:
    slot_id: str
    pool: str
    host: str
    cuda_device: int
    vram_gb: int
    remote_repo_root: str | None = None
    remote_python: str | None = None


@dataclass(slots=True)
class DAGJob:
    job_id: str
    stage: str
    task_id: str
    policy_id: str
    train_seed: int
    split_seed: int
    gpu_pool: str
    depends_on: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    expected_outputs: list[str] = field(default_factory=list)
    assigned_slot: str | None = None

    def spec_sha256(self) -> str:
        doc = {
            "job_id": self.job_id,
            "stage": self.stage,
            "task_id": self.task_id,
            "policy_id": self.policy_id,
            "train_seed": self.train_seed,
            "split_seed": self.split_seed,
            "params": self.params,
        }
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def build_default_16gpu_cluster() -> list[GPUSlot]:
    slots: list[GPUSlot] = []
    for i in range(8):
        slots.append(GPUSlot(f"pro5000_{i}", "pro5000_48gb", "workstation_pro5000", i, 48))
    for i in range(8):
        slots.append(GPUSlot(f"rtx4090_{i}", "rtx4090_24gb", "cluster_4090", i, 24))
    return slots


def parse_cluster_from_suite(suite_doc: Mapping[str, Any]) -> list[GPUSlot]:
    cluster_cfg = suite_doc.get("cluster")
    if not cluster_cfg:
        return build_default_16gpu_cluster()
    slots: list[GPUSlot] = []
    for pool_entry in cluster_cfg.get("pools", []):
        pool_name = str(pool_entry["name"])
        host = str(pool_entry.get("host", "localhost"))
        vram = int(pool_entry.get("vram_gb", 48 if "5000" in pool_name else 24))
        rem_repo = pool_entry.get("remote_repo_root")
        rem_py = pool_entry.get("remote_python")
        for dev_id in pool_entry.get("gpu_ids", []):
            slots.append(
                GPUSlot(
                    f"{pool_name}_gpu{dev_id}",
                    pool_name,
                    host,
                    int(dev_id),
                    vram,
                    remote_repo_root=rem_repo,
                    remote_python=rem_py,
                )
            )
    return slots or build_default_16gpu_cluster()


def _load_canonical_task_table() -> dict[str, dict[str, Any]]:
    path = CONFIGS_DIR / "twin26" / "tasks_twin26.json"
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        for track_list in doc.get("tracks", {}).values():
            for entry in track_list:
                out[str(entry["task_id"])] = dict(entry)
    try:
        from sensetwin.envs.sim2real_bench import all_tasks

        for tid, tdef in all_tasks().items():
            out.setdefault(tid, {})["duration_s"] = float(getattr(tdef, "duration_s", 15.0))
    except Exception:
        pass
    return out


def _load_canonical_eval_protocol() -> dict[str, Any]:
    path = CONFIGS_DIR / "twin26" / "eval_protocol.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def validate_suite_config(suite_doc: Mapping[str, Any]) -> None:
    proto = suite_doc.get("protocol", {})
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

    unknown_policies = [p for p in policies if p not in TWIN26_POLICIES]
    if unknown_policies:
        raise KeyError(f"Suite references unknown Twin26 policies: {unknown_policies}")

    for intv in suite_doc.get("causal_interventions", []):
        if intv not in CAUSAL_INTERVENTIONS:
            raise ValueError(f"Suite references unknown causal intervention {intv!r}")


def acquire_exclusive_lockfile(lock_path: Path, payload: Mapping[str, Any]) -> bool:
    """Atomically creates `lock_path` using `O_CREAT | O_EXCL`; returns `False` if already held."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps(dict(payload)).encode("utf-8"))
    finally:
        os.close(fd)
    return True


class Twin26DAGScheduler:
    """Compiles a Twin26 suite JSON into an executable, resumable, dual-pool multi-GPU job graph."""

    def __init__(
        self,
        suite_path: str | Path,
        *,
        run_root: str | Path | None = None,
        dataset_root: str | Path | None = None,
        synthetic_eval: bool = False,
    ) -> None:
        self.suite_path = Path(suite_path).resolve()
        self.suite_doc = json.loads(self.suite_path.read_text(encoding="utf-8"))
        validate_suite_config(self.suite_doc)
        self.synthetic_eval = bool(synthetic_eval)

        suite_name = str(self.suite_doc.get("suite_id", self.suite_path.stem))
        if run_root is not None:
            self.run_root = Path(run_root).resolve()
        elif self.suite_doc.get("run_root"):
            self.run_root = self._resolve_repo_or_abs_path(self.suite_doc["run_root"])
        else:
            self.run_root = (Path(REPO_ROOT) / "runs" / "twin26" / suite_name).resolve()

        if dataset_root is not None:
            self.dataset_root = Path(dataset_root).resolve()
        elif self.suite_doc.get("dataset_root"):
            self.dataset_root = self._resolve_repo_or_abs_path(self.suite_doc["dataset_root"])
        else:
            self.dataset_root = (Path(REPO_ROOT) / "outputs" / "sim2real_bench").resolve()
        self.task_table = _load_canonical_task_table()
        self.eval_proto = _load_canonical_eval_protocol()
        self.cluster = parse_cluster_from_suite(self.suite_doc)
        self.jobs: list[DAGJob] = self._compile_dag()
        self._assign_initial_preview_slots()

    @staticmethod
    def _resolve_repo_or_abs_path(raw_path: str | Path) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p.resolve()
        return (Path(REPO_ROOT) / p).resolve()

    def _dataset_h5_for_task(self, task_id: str) -> Path:
        override = (self.suite_doc.get("dataset_paths") or {}).get(task_id)
        if override:
            return self._resolve_repo_or_abs_path(override)
        return (self._resolve_repo_or_abs_path(self.dataset_root) / task_id / "dataset_twin26_224" / f"{task_id}_episodes.h5").resolve()

    def _task_eval_timing(self, task_id: str) -> tuple[int, int]:
        meta = self.task_table.get(task_id, {})
        handoff = int(meta.get("handoff_step", 45))
        dur_s = float(meta.get("duration_s", 15.0))
        max_steps = int(self.suite_doc.get("protocol", {}).get("eval_max_steps", round(dur_s * CANONICAL_CONTROL_HZ)))
        return handoff, max(handoff + 8, max_steps)

    def _compile_dag(self) -> list[DAGJob]:
        self.run_root = self._resolve_repo_or_abs_path(self.run_root)
        self.dataset_root = self._resolve_repo_or_abs_path(self.dataset_root)
        proto = self.suite_doc.get("protocol", {})
        eval_defaults = self.eval_proto.get("evaluation", {})
        split_seed = int(proto.get("split_seed", 2026))
        train_seeds = [int(s) for s in proto.get("train_seeds", [0, 1, 2])]
        max_steps = int(proto.get("max_steps", 20000))
        batch_size = int(proto.get("batch_size", 32))
        eval_modes = list(proto.get("eval_modes", eval_defaults.get("modes", ["full_episode", "paired_contact_start"])))
        eval_episodes = int(proto.get("eval_episodes", eval_defaults.get("episodes_per_seed", 50)))
        start_seed = int(proto.get("eval_start_seed", eval_defaults.get("start_seed", 10000)))
        interventions = list(self.suite_doc.get("causal_interventions", []))
        external_mode = str(proto.get("external_mode", "real"))
        eval_tag = "_synthetic" if self.synthetic_eval else ""

        jobs: list[DAGJob] = []
        tasks: list[str] = [str(t) for t in self.suite_doc["tasks"]]
        policies: list[str] = [str(p) for p in self.suite_doc["policies"]]

        for tid in tasks:
            h5_p = self._dataset_h5_for_task(tid)
            jobs.append(
                DAGJob(
                    job_id=f"verify__{tid}",
                    stage="verify",
                    task_id=tid,
                    policy_id="__dataset__",
                    train_seed=0,
                    split_seed=split_seed,
                    gpu_pool="rtx4090_24gb",
                    depends_on=[],
                    params={"dataset_path": str(h5_p)},
                    expected_outputs=[str(h5_p.with_suffix(".version.json"))],
                )
            )

        for tid in tasks:
            h5_p = self._dataset_h5_for_task(tid)
            handoff_step, ep_max_steps = self._task_eval_timing(tid)
            for pid in policies:
                desc = TWIN26_POLICIES[pid]
                for t_seed in train_seeds:
                    train_id = f"train__{tid}__{pid}__s{t_seed}"
                    out_dir = self.run_root / tid / pid / f"seed_{t_seed}"
                    ckpt_path = out_dir / "deploy_zero_overhead.pt"
                    train_job = DAGJob(
                        job_id=train_id,
                        stage="train",
                        task_id=tid,
                        policy_id=pid,
                        train_seed=t_seed,
                        split_seed=split_seed,
                        gpu_pool=desc.gpu_pool,
                        depends_on=[f"verify__{tid}"],
                        params={
                            "dataset_path": str(h5_p),
                            "out_dir": str(out_dir),
                            "max_steps": max_steps,
                            "batch_size": batch_size,
                            "external_mode": external_mode,
                        },
                        expected_outputs=[str(ckpt_path), str(out_dir / "train_summary.json")],
                    )
                    jobs.append(train_job)
                    upstream_train_sha = train_job.spec_sha256()

                    for emode in eval_modes:
                        eval_id = f"eval{eval_tag}__{emode}__{tid}__{pid}__s{t_seed}"
                        eval_out = out_dir / f"eval{eval_tag}_{emode}.json"
                        jobs.append(
                            DAGJob(
                                job_id=eval_id,
                                stage="eval",
                                task_id=tid,
                                policy_id=pid,
                                train_seed=t_seed,
                                split_seed=split_seed,
                                gpu_pool=desc.gpu_pool,
                                depends_on=[train_id],
                                params={
                                    "checkpoint": str(ckpt_path),
                                    "mode": emode,
                                    "episodes": eval_episodes,
                                    "start_seed": start_seed,
                                    "handoff_step": handoff_step,
                                    "max_steps": ep_max_steps,
                                    "synthetic_eval": self.synthetic_eval,
                                    "external_mode": external_mode,
                                    "upstream_train_spec_sha256": upstream_train_sha,
                                    "out_json": str(eval_out),
                                },
                                expected_outputs=[str(eval_out)],
                            )
                        )

                    if interventions:
                        intv_id = f"intervene{eval_tag}__{tid}__{pid}__s{t_seed}"
                        intv_out = out_dir / f"eval{eval_tag}_causal_interventions.json"
                        jobs.append(
                            DAGJob(
                                job_id=intv_id,
                                stage="intervene",
                                task_id=tid,
                                policy_id=pid,
                                train_seed=t_seed,
                                split_seed=split_seed,
                                gpu_pool=desc.gpu_pool,
                                depends_on=[train_id],
                                params={
                                    "checkpoint": str(ckpt_path),
                                    "mode": "paired_contact_start",
                                    "interventions": interventions,
                                    "episodes": eval_episodes,
                                    "start_seed": start_seed,
                                    "handoff_step": handoff_step,
                                    "max_steps": ep_max_steps,
                                    "synthetic_eval": self.synthetic_eval,
                                    "external_mode": external_mode,
                                    "upstream_train_spec_sha256": upstream_train_sha,
                                    "out_json": str(intv_out),
                                },
                                expected_outputs=[str(intv_out)],
                            )
                        )
        return jobs

    def _assign_initial_preview_slots(self) -> None:
        pool_map: dict[str, list[GPUSlot]] = {"pro5000_48gb": [], "rtx4090_24gb": []}
        for s in self.cluster:
            pool_map.setdefault(s.pool, []).append(s)
        counters = {k: 0 for k in pool_map}
        for job in self.jobs:
            candidates = pool_map.get(job.gpu_pool) or self.cluster
            slot = candidates[counters.get(job.gpu_pool, 0) % len(candidates)]
            counters[job.gpu_pool] = counters.get(job.gpu_pool, 0) + 1
            job.assigned_slot = slot.slot_id

    @staticmethod
    def _short_dag_key(job_id: str) -> str:
        return (
            f"{job_id[:36]}__{hashlib.sha256(job_id.encode('utf-8')).hexdigest()[:12]}"
            if len(job_id) > 50
            else job_id
        )

    def job_state_dir(self, job_id: str) -> Path:
        return self._resolve_repo_or_abs_path(self.run_root) / "_dag_state" / self._short_dag_key(job_id)

    def _legacy_job_state_dir(self, job_id: str) -> Path:
        return self._resolve_repo_or_abs_path(self.run_root) / "_dag_state" / job_id

    _PATH_PARAM_KEYS: tuple[str, ...] = ("dataset_path", "out_dir", "checkpoint", "out_json")

    @classmethod
    def _canonicalize_params_for_equivalence(
        cls,
        params: Mapping[str, Any],
        *,
        ignore_upstream_train_sha: bool = False,
    ) -> dict[str, Any]:
        norm: dict[str, Any] = {}
        for k, v in params.items():
            if ignore_upstream_train_sha and k == "upstream_train_spec_sha256":
                continue
            if k in cls._PATH_PARAM_KEYS and isinstance(v, (str, Path)):
                norm[k] = str(cls._resolve_repo_or_abs_path(v))
            else:
                norm[k] = v
        return norm

    @classmethod
    def _untyped_legacy_equivalent_shas(
        cls,
        job: DAGJob,
        valid_train_shas: set[str] | None = None,
    ) -> set[str]:
        repo_res = Path(REPO_ROOT).resolve()
        param_choices: dict[str, list[Any]] = {}
        for k, v in job.params.items():
            if k == "upstream_train_spec_sha256" and valid_train_shas:
                param_choices[k] = sorted(valid_train_shas | {str(v)})
            elif k in cls._PATH_PARAM_KEYS and isinstance(v, (str, Path)):
                resolved = cls._resolve_repo_or_abs_path(v)
                variants = [str(resolved), resolved.as_posix()]
                if resolved.is_relative_to(repo_res):
                    rel = resolved.relative_to(repo_res)
                    variants.extend([str(rel), rel.as_posix()])
                param_choices[k] = list(dict.fromkeys(variants))
            else:
                param_choices[k] = [v]

        keys = list(param_choices.keys())
        combos: list[dict[str, Any]] = [{}]
        for k in keys:
            combos = [{**c, k: opt} for c in combos for opt in param_choices[k]]
        shas: set[str] = set()
        for p_variant in combos:
            cand = DAGJob(
                job_id=job.job_id,
                stage=job.stage,
                task_id=job.task_id,
                policy_id=job.policy_id,
                train_seed=job.train_seed,
                split_seed=job.split_seed,
                gpu_pool=job.gpu_pool,
                depends_on=list(job.depends_on),
                params=p_variant,
                expected_outputs=list(job.expected_outputs),
            )
            shas.add(cand.spec_sha256())
        return shas

    @classmethod
    def _marker_matches_job_spec(
        cls,
        job: DAGJob,
        doc: Mapping[str, Any],
        *,
        valid_train_shas: set[str] | None = None,
    ) -> bool:
        rec_sha = doc.get("spec_sha256")
        if not isinstance(rec_sha, str) or not rec_sha:
            return False
        if rec_sha == job.spec_sha256():
            jraw_exact = doc.get("job")
            if isinstance(jraw_exact, dict):
                rec_up = (jraw_exact.get("params") or {}).get("upstream_train_spec_sha256")
                if valid_train_shas and rec_up and rec_up not in valid_train_shas:
                    return False
            return True

        jraw = doc.get("job")
        if isinstance(jraw, dict):
            try:
                rec_job = DAGJob(
                    job_id=str(jraw["job_id"]),
                    stage=str(jraw["stage"]),
                    task_id=str(jraw["task_id"]),
                    policy_id=str(jraw["policy_id"]),
                    train_seed=int(jraw["train_seed"]),
                    split_seed=int(jraw["split_seed"]),
                    gpu_pool=str(jraw["gpu_pool"]),
                    depends_on=list(jraw.get("depends_on", [])),
                    params=dict(jraw.get("params", {})),
                    expected_outputs=list(jraw.get("expected_outputs", [])),
                    assigned_slot=jraw.get("assigned_slot"),
                )
            except (KeyError, TypeError, ValueError):
                return False
            if rec_job.spec_sha256() != rec_sha:
                return False
            if (
                rec_job.job_id,
                rec_job.stage,
                rec_job.task_id,
                rec_job.policy_id,
                rec_job.train_seed,
                rec_job.split_seed,
                list(rec_job.depends_on),
            ) != (
                job.job_id,
                job.stage,
                job.task_id,
                job.policy_id,
                job.train_seed,
                job.split_seed,
                list(job.depends_on),
            ):
                return False
            rec_outs = [str(cls._resolve_repo_or_abs_path(p)) for p in rec_job.expected_outputs]
            cur_outs = [str(cls._resolve_repo_or_abs_path(p)) for p in job.expected_outputs]
            if rec_outs != cur_outs:
                return False
            ignore_up = job.stage in ("eval", "intervene")
            if cls._canonicalize_params_for_equivalence(
                rec_job.params, ignore_upstream_train_sha=ignore_up
            ) != cls._canonicalize_params_for_equivalence(job.params, ignore_upstream_train_sha=ignore_up):
                return False
            if ignore_up and valid_train_shas is not None:
                rec_up_sha = rec_job.params.get("upstream_train_spec_sha256")
                if rec_up_sha and rec_up_sha not in valid_train_shas:
                    return False
            return True

        return rec_sha in cls._untyped_legacy_equivalent_shas(job, valid_train_shas)

    @classmethod
    def _completed_marker_at(
        cls,
        run_root: Path,
        job: DAGJob,
        *,
        valid_train_shas: set[str] | None = None,
    ) -> dict[str, Any] | None:
        root_res = cls._resolve_repo_or_abs_path(run_root)
        try:
            if not all(cls._resolve_repo_or_abs_path(out_p).is_file() for out_p in job.expected_outputs):
                return None
        except OSError:
            return None
        dag_state = root_res / "_dag_state"
        short_done = dag_state / cls._short_dag_key(job.job_id) / "done.json"
        try:
            raw = short_done.read_text(encoding="utf-8")
        except FileNotFoundError:
            if len(job.job_id) <= 50:
                return None
            legacy_done = dag_state / job.job_id / "done.json"
            try:
                raw = legacy_done.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return None
        except (OSError, UnicodeDecodeError):
            # Current shortened marker path exists (unreadable/corrupt UTF-8/directory) -> authoritative reject!
            return None
        try:
            doc = json.loads(raw)
        except ValueError:
            return None
        if not (
            isinstance(doc, dict)
            and doc.get("job_id", job.job_id) == job.job_id
            and doc.get("status", "done") == "done"
            and cls._marker_matches_job_spec(job, doc, valid_train_shas=valid_train_shas)
        ):
            return None
        cid = doc.get("completion_id")
        if cid is not None and (not isinstance(cid, str) or not cid):
            return None
        return doc

    def _completed_marker(self, job: DAGJob) -> dict[str, Any] | None:
        return self._completed_marker_at(self.run_root, job)

    @classmethod
    def _validated_done_doc_at(
        cls,
        run_root: Path,
        job: DAGJob,
        job_map: Mapping[str, DAGJob],
        memo: dict[str, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        if job.job_id in memo:
            return memo[job.job_id]
        memo[job.job_id] = None

        parent_docs: dict[str, dict[str, Any]] = {}
        valid_train_shas: set[str] = set()
        for dep_id in job.depends_on:
            parent = job_map.get(dep_id)
            if parent is None:
                return None
            parent_doc = cls._validated_done_doc_at(run_root, parent, job_map, memo)
            if parent_doc is None:
                return None
            parent_docs[dep_id] = parent_doc
            if parent.stage == "train":
                valid_train_shas.add(parent.spec_sha256())
                norm_parent = DAGJob(
                    job_id=parent.job_id,
                    stage=parent.stage,
                    task_id=parent.task_id,
                    policy_id=parent.policy_id,
                    train_seed=parent.train_seed,
                    split_seed=parent.split_seed,
                    gpu_pool=parent.gpu_pool,
                    depends_on=list(parent.depends_on),
                    params=cls._canonicalize_params_for_equivalence(parent.params),
                    expected_outputs=[str(cls._resolve_repo_or_abs_path(p)) for p in parent.expected_outputs],
                    assigned_slot=parent.assigned_slot,
                )
                valid_train_shas.add(norm_parent.spec_sha256())
                valid_train_shas |= cls._untyped_legacy_equivalent_shas(norm_parent)
                p_rec_sha = parent_doc.get("spec_sha256")
                if isinstance(p_rec_sha, str) and p_rec_sha:
                    valid_train_shas.add(p_rec_sha)

        req_train_sha = job.params.get("upstream_train_spec_sha256") if isinstance(job.params, dict) else None
        if req_train_sha and valid_train_shas and req_train_sha not in valid_train_shas:
            return None

        doc = cls._completed_marker_at(
            run_root,
            job,
            valid_train_shas=valid_train_shas if valid_train_shas else None,
        )
        if doc is None:
            return None
        has_up_map = "upstream_completion_ids" in doc
        up_map = doc.get("upstream_completion_ids")
        if has_up_map and not isinstance(up_map, dict):
            return None
        for dep_id, parent_doc in parent_docs.items():
            parent_cid = parent_doc.get("completion_id")
            if has_up_map:
                assert isinstance(up_map, dict)
                if dep_id not in up_map or up_map[dep_id] != parent_cid:
                    return None
            else:
                # Legacy child marker without upstream_completion_ids is valid ONLY if parent is also legacy
                if parent_cid is not None:
                    return None
        memo[job.job_id] = doc
        return doc

    def _validated_done_doc(
        self,
        job: DAGJob,
        job_map: Mapping[str, DAGJob],
        memo: dict[str, dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        return self._validated_done_doc_at(self.run_root, job, job_map, memo)

    @staticmethod
    def _is_dag_root_dir(candidate_dir: Path) -> bool:
        try:
            if (candidate_dir / "dag_plan.json").is_file():
                return True
        except OSError:
            pass
        dag_dir = candidate_dir / "_dag_state"
        is_dir_fn = getattr(dag_dir, "is_dir", None)
        if callable(is_dir_fn):
            try:
                return bool(is_dir_fn())
            except OSError:
                return False
        return any(True for _ in dag_dir.rglob("done.json"))

    @classmethod
    def _find_owning_dag_root(cls, resolved_report_path: Path) -> Path | None:
        for parent_dir in resolved_report_path.parents:
            if cls._is_dag_root_dir(parent_dir):
                return parent_dir
        return None

    @classmethod
    def validated_eval_report_tokens(cls, run_root: Path) -> tuple[bool, dict[Path, tuple[Any, ...]]]:
        """Returns `(is_dag_managed, {resolved_report_path: provenance_token})` for a DAG `run_root`."""
        root_res = Path(run_root).resolve()
        dag_state_root = root_res / "_dag_state"
        marker_paths = [p.resolve() for p in sorted(root_res.rglob("done.json")) if p.resolve().is_relative_to(dag_state_root)]
        is_dag_managed = bool(marker_paths) or cls._is_dag_root_dir(root_res)
        if not is_dag_managed:
            return False, {}
        if not marker_paths:
            return True, {}

        job_map: dict[str, DAGJob] = {}
        authoritative_seen: set[str] = set()
        untyped_legacy_ids: set[str] = set()
        for mp in marker_paths:
            try:
                raw = mp.read_text(encoding="utf-8")
                doc = json.loads(raw)
            except (OSError, UnicodeDecodeError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            jraw = doc.get("job")
            if isinstance(jraw, dict):
                try:
                    job = DAGJob(
                        job_id=str(jraw["job_id"]),
                        stage=str(jraw["stage"]),
                        task_id=str(jraw["task_id"]),
                        policy_id=str(jraw["policy_id"]),
                        train_seed=int(jraw["train_seed"]),
                        split_seed=int(jraw["split_seed"]),
                        gpu_pool=str(jraw["gpu_pool"]),
                        depends_on=list(jraw.get("depends_on", [])),
                        params=dict(jraw.get("params", {})),
                        expected_outputs=list(jraw.get("expected_outputs", [])),
                        assigned_slot=jraw.get("assigned_slot"),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                short_p = (dag_state_root / cls._short_dag_key(job.job_id) / "done.json").resolve()
                legacy_p = (dag_state_root / job.job_id / "done.json").resolve()
                if mp == short_p:
                    job_map[job.job_id] = job
                    authoritative_seen.add(job.job_id)
                elif mp == legacy_p and job.job_id not in authoritative_seen:
                    job_map[job.job_id] = job
            elif doc.get("status", "done") == "done" and isinstance(doc.get("job_id"), str):
                untyped_legacy_ids.add(doc["job_id"])

        missing_legacy = untyped_legacy_ids - set(job_map.keys())
        if missing_legacy:
            for sname in (
                "main_table1_16gpus.json",
                "track_3d.json",
                "track_tactile.json",
                "track_audio.json",
                "track_omni_ablation_and_causal.json",
            ):
                sf = CONFIGS_DIR / "twin26" / sname
                try:
                    sdoc = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for syn in (False, True):
                    try:
                        helper = cls.__new__(cls)
                        helper.suite_path = sf
                        helper.suite_doc = sdoc
                        helper.synthetic_eval = syn
                        helper.run_root = root_res
                        helper.dataset_root = Path(sdoc.get("dataset_root") or (REPO_ROOT / "outputs" / "sim2real_bench"))
                        helper.task_table = _load_canonical_task_table()
                        helper.eval_proto = _load_canonical_eval_protocol()
                        helper.cluster = parse_cluster_from_suite(sdoc)
                        for cj in helper._compile_dag():
                            if cj.job_id in missing_legacy and cj.job_id not in job_map:
                                job_map[cj.job_id] = cj
                    except Exception:
                        continue

        memo: dict[str, dict[str, Any] | None] = {}
        tokens: dict[Path, tuple[Any, ...]] = {}
        for job in job_map.values():
            if job.stage not in ("eval", "intervene"):
                continue
            vdoc = cls._validated_done_doc_at(root_res, job, job_map, memo)
            if vdoc is not None:
                up_raw = vdoc.get("upstream_completion_ids")
                up_tuple = (
                    tuple(sorted((str(k), v) for k, v in up_raw.items()))
                    if isinstance(up_raw, dict)
                    else ()
                )
                tok = (job.job_id, vdoc.get("spec_sha256"), vdoc.get("completion_id"), up_tuple)
                for out_p in job.expected_outputs:
                    tokens[cls._resolve_repo_or_abs_path(out_p)] = tok
        return True, tokens

    @classmethod
    def allowed_eval_report_paths(cls, run_root: Path) -> tuple[bool, set[Path]]:
        """Returns `(is_dag_managed, valid_eval_report_paths)` enforcing recursive DAG provenance before table export."""
        is_dag, tokens = cls.validated_eval_report_tokens(run_root)
        return is_dag, set(tokens.keys())

    @classmethod
    def snapshot_report_provenance(cls, report_paths: list[Path]) -> dict[Path, tuple[Any, ...]]:
        """Snapshots per-report provenance tokens (resolving nearest owning DAG root per file)."""
        snap: dict[Path, tuple[Any, ...]] = {}
        owner_cache: dict[Path, dict[Path, tuple[Any, ...]]] = {}
        for p in report_paths:
            path_res = p.resolve()
            owner = cls._find_owning_dag_root(path_res)
            if owner is None:
                snap[path_res] = ("standalone",)
            else:
                if owner not in owner_cache:
                    ok, tok_map = cls.validated_eval_report_tokens(owner)
                    owner_cache[owner] = tok_map if ok else {}
                if path_res in owner_cache[owner]:
                    snap[path_res] = (owner, owner_cache[owner][path_res])
        return snap

    def is_job_done(
        self,
        job: DAGJob,
        *,
        _job_map: Mapping[str, DAGJob] | None = None,
        _memo: dict[str, dict[str, Any] | None] | None = None,
    ) -> bool:
        jmap = _job_map if _job_map is not None else {j.job_id: j for j in self.jobs}
        memo = _memo if _memo is not None else {}
        return self._validated_done_doc(job, jmap, memo) is not None

    def plan_summary(self) -> dict[str, Any]:
        by_stage: dict[str, int] = {}
        by_pool: dict[str, int] = {}
        done_count = 0
        jmap = {j.job_id: j for j in self.jobs}
        memo: dict[str, dict[str, Any] | None] = {}
        for j in self.jobs:
            by_stage[j.stage] = by_stage.get(j.stage, 0) + 1
            by_pool[j.gpu_pool] = by_pool.get(j.gpu_pool, 0) + 1
            if self.is_job_done(j, _job_map=jmap, _memo=memo):
                done_count += 1
        return {
            "suite_id": self.suite_doc.get("suite_id", self.suite_path.stem),
            "description": self.suite_doc.get("description", ""),
            "synthetic_eval": self.synthetic_eval,
            "run_root": str(self.run_root),
            "total_jobs": len(self.jobs),
            "completed_jobs": done_count,
            "pending_jobs": len(self.jobs) - done_count,
            "jobs_by_stage": by_stage,
            "jobs_by_gpu_pool": by_pool,
            "cluster_gpus": len(self.cluster),
            "cluster_slots": [asdict(s) for s in self.cluster],
            "contracts": {
                "min_resolution_px": MIN_RESOLUTION_PX,
                "chunk_size": CANONICAL_CHUNK_SIZE,
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "control_hz": CANONICAL_CONTROL_HZ,
            },
            "sample_jobs": [asdict(j) for j in self.jobs[:12]],
        }

    @staticmethod
    def _rebase_path_for_remote(local_path_str: str, remote_repo_root: str) -> str:
        """Translates coordinator-side paths into POSIX paths under `remote_repo_root` (zero Windows backslashes)."""
        r_root = PurePosixPath(remote_repo_root.replace("\\", "/"))
        p_local = Path(local_path_str)
        try:
            rel = p_local.resolve().relative_to(REPO_ROOT.resolve())
            return (r_root / PurePosixPath(*rel.parts)).as_posix()
        except Exception:
            pass
        if not p_local.is_absolute():
            return (r_root / PurePosixPath(*p_local.parts)).as_posix()
        posix_raw = str(local_path_str).replace("\\", "/")
        if posix_raw.startswith("/"):
            return PurePosixPath(posix_raw).as_posix()
        # Windows drive path outside REPO_ROOT (e.g. tmp_path in unit tests): map under remote_repo_root/_remote_mapped
        parts = [pt for pt in p_local.parts if ":" not in pt and pt not in ("\\", "/")]
        return (r_root / "_remote_mapped" / PurePosixPath(*parts)).as_posix()

    def build_job_command(
        self,
        job: DAGJob,
        slot: GPUSlot,
        *,
        use_cuda: bool | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Builds `(argv, env_overrides)` properly pairing `CUDA_VISIBLE_DEVICES=<slot>` with `--device cuda:0`!"""
        is_remote = slot.host not in ("localhost", "127.0.0.1")
        cuda_ok = self._cuda_available() if (use_cuda is None and not is_remote) else (True if use_cuda is None else bool(use_cuda))
        # Inside CUDA_VISIBLE_DEVICES=<slot.cuda_device>, the visible PyTorch device index is ALWAYS cuda:0!
        visible_device = "cuda:0" if cuda_ok else "cpu"

        if is_remote:
            rem_root_str = (slot.remote_repo_root or "/workspace/SenseTwin").replace("\\", "/")
            rem_root = PurePosixPath(rem_root_str)
            script = (rem_root / "scripts" / "twin26.py").as_posix()
            py = (slot.remote_python or "python3").replace("\\", "/")
            map_p = lambda s: self._rebase_path_for_remote(str(s), rem_root.as_posix())
        else:
            rem_root = None
            script = str(REPO_ROOT / "scripts" / "twin26.py")
            py = sys.executable
            map_p = lambda s: str(s)

        if job.stage == "verify":
            inner = [py, script, "verify-data", "--dataset", map_p(job.params["dataset_path"])]
        elif job.stage == "train":
            inner = [
                py,
                script,
                "train",
                "--policy",
                job.policy_id,
                "--dataset",
                map_p(job.params["dataset_path"]),
                "--out",
                map_p(job.params["out_dir"]),
                "--steps",
                str(job.params["max_steps"]),
                "--batch-size",
                str(job.params["batch_size"]),
                "--seed",
                str(job.train_seed),
                "--split-seed",
                str(job.split_seed),
                "--external-mode",
                str(job.params.get("external_mode", "real")),
                "--device",
                visible_device,
            ]
        elif job.stage in ("eval", "intervene"):
            intvs = ",".join(job.params["interventions"]) if job.stage == "intervene" else "clean"
            inner = [
                py,
                script,
                "eval",
                "--checkpoint",
                map_p(job.params["checkpoint"]),
                "--mode",
                job.params["mode"],
                "--episodes",
                str(job.params["episodes"]),
                "--start-seed",
                str(job.params["start_seed"]),
                "--handoff-step",
                str(job.params["handoff_step"]),
                "--max-steps",
                str(job.params["max_steps"]),
                "--interventions",
                intvs,
                "--device",
                visible_device,
                "--out",
                map_p(job.params["out_json"]),
            ]
            if job.params.get("synthetic_eval", False):
                inner.append("--synthetic-env")
            if job.params.get("external_mode") == "smoke_surrogate":
                inner.append("--allow-surrogate")
        else:
            raise ValueError(f"Unknown DAG stage {job.stage!r}")

        if is_remote:
            assert rem_root is not None
            quoted = " ".join(shlex.quote(part) for part in inner)
            remote_sh = f"cd {shlex.quote(rem_root.as_posix())} && CUDA_VISIBLE_DEVICES={int(slot.cuda_device)} {quoted}"
            return ["ssh", "-o", "BatchMode=yes", slot.host, remote_sh], {}

        return inner, {"CUDA_VISIBLE_DEVICES": str(slot.cuda_device)}

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def execute(
        self,
        *,
        dry_run: bool = False,
        resume: bool = True,
        max_parallel: int | None = None,
        allow_ssh: bool = False,
    ) -> dict[str, Any]:
        self.run_root.mkdir(parents=True, exist_ok=True)
        plan_path = self.run_root / "dag_plan.json"
        plan_path.write_text(json.dumps(self.plan_summary(), indent=2, ensure_ascii=False), encoding="utf-8")
        if dry_run:
            return self.plan_summary()

        remote_hosts = sorted({s.host for s in self.cluster if s.host not in ("localhost", "127.0.0.1")})
        if remote_hosts and not allow_ssh:
            raise RuntimeError(
                f"Cluster config targets remote SSH host(s) {remote_hosts}. "
                "Pass allow_ssh=True (--allow-ssh) for distributed SSH dispatch, or set cluster host='localhost'."
            )

        workers = min(len(self.cluster), int(max_parallel or len(self.cluster)))
        available_slots = list(self.cluster)
        slot_lock = threading.Lock()

        def acquire_slot(required_pool: str) -> GPUSlot | None:
            with slot_lock:
                for idx, s in enumerate(available_slots):
                    if s.pool == required_pool:
                        return available_slots.pop(idx)
                if required_pool == "rtx4090_24gb":
                    for idx, s in enumerate(available_slots):
                        if s.pool == "pro5000_48gb":
                            return available_slots.pop(idx)
                if available_slots and all(s.pool != required_pool for s in self.cluster):
                    return available_slots.pop(0)
                return None

        def release_slot(slot: GPUSlot) -> None:
            with slot_lock:
                available_slots.append(slot)

        completed: set[str] = set()
        failed: dict[str, str] = {}
        if resume:
            jmap_init = {j.job_id: j for j in self.jobs}
            memo_init: dict[str, dict[str, Any] | None] = {}
            for j in self.jobs:
                if self.is_job_done(j, _job_map=jmap_init, _memo=memo_init):
                    completed.add(j.job_id)

        pending = {j.job_id: j for j in self.jobs if j.job_id not in completed}

        def run_one(job: DAGJob, slot: GPUSlot) -> tuple[str, bool, str]:
            sdir = self.job_state_dir(job.job_id)
            sdir.mkdir(parents=True, exist_ok=True)
            lock_p = sdir / "running.lock"
            log_p = sdir / "job.log"
            if not acquire_exclusive_lockfile(lock_p, {"slot": slot.slot_id, "pid": os.getpid(), "started": time.time()}):
                release_slot(slot)
                return job.job_id, False, f"exclusive_lock_held ({lock_p})"

            cmd, env_overrides = self.build_job_command(job, slot)
            env = os.environ.copy()
            env.update(env_overrides)
            t0 = time.monotonic()
            try:
                # Snapshot upstream completion IDs BEFORE launching child so concurrent writers replacing an
                # upstream artifact mid-run are detected and rejected before publishing done.json!
                jmap_pre = {j.job_id: j for j in self.jobs}
                memo_pre: dict[str, dict[str, Any] | None] = {}
                pre_upstream_cids: dict[str, str | None] = {}
                for dep_id in job.depends_on:
                    dep_job = jmap_pre.get(dep_id)
                    dep_doc = self._validated_done_doc(dep_job, jmap_pre, memo_pre) if dep_job is not None else None
                    if dep_doc is None:
                        return job.job_id, False, f"upstream_incomplete ({dep_id})"
                    pre_upstream_cids[dep_id] = dep_doc.get("completion_id")

                # Invalidate any prior completion marker BEFORE launching child so a failed replacement run
                # that partially overwrites artifacts can never be mistakenly accepted on rollback!
                stage_doc = {
                    "job_id": job.job_id,
                    "status": "in_progress",
                    "spec_sha256": None,
                    "target_spec_sha256": job.spec_sha256(),
                    "expected_upstream_completion_ids": pre_upstream_cids,
                    "job": asdict(job),
                    "slot": slot.slot_id,
                    "started_at": time.time(),
                }
                tmp_stage = sdir / f"done.{os.getpid()}.tmp"
                tmp_stage.write_text(json.dumps(stage_doc, indent=2), encoding="utf-8")
                os.replace(tmp_stage, sdir / "done.json")

                with open(log_p, "w", encoding="utf-8") as lf:
                    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
                if proc.returncode == 0 and all(self._resolve_repo_or_abs_path(p).is_file() for p in job.expected_outputs):
                    import uuid as _uuid

                    jmap_now = {j.job_id: j for j in self.jobs}
                    memo_now: dict[str, dict[str, Any] | None] = {}
                    upstream_cids: dict[str, str | None] = {}
                    for dep_id in job.depends_on:
                        dep_job = jmap_now.get(dep_id)
                        dep_doc = self._validated_done_doc(dep_job, jmap_now, memo_now) if dep_job is not None else None
                        if dep_doc is None:
                            return job.job_id, False, f"upstream_incomplete ({dep_id})"
                        upstream_cids[dep_id] = dep_doc.get("completion_id")
                    if upstream_cids != pre_upstream_cids:
                        return job.job_id, False, "upstream_changed"

                    done_doc = {
                        "job_id": job.job_id,
                        "status": "done",
                        "spec_sha256": job.spec_sha256(),
                        "completion_id": _uuid.uuid4().hex,
                        "upstream_completion_ids": upstream_cids,
                        "job": asdict(job),
                        "slot": slot.slot_id,
                        "elapsed_s": round(time.monotonic() - t0, 3),
                        "command": cmd,
                    }
                    tmp_done = sdir / f"done.{os.getpid()}.tmp"
                    tmp_done.write_text(json.dumps(done_doc, indent=2), encoding="utf-8")
                    os.replace(tmp_done, sdir / "done.json")
                    if len(job.job_id) > 50:
                        try:
                            (self._legacy_job_state_dir(job.job_id) / "done.json").unlink(missing_ok=True)
                        except OSError:
                            pass
                    return job.job_id, True, ""
                return job.job_id, False, f"rc={proc.returncode} (see {log_p})"
            except OSError as exc:
                return job.job_id, False, f"os_error={exc}"
            finally:
                lock_p.unlink(missing_ok=True)
                release_slot(slot)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            inflight: dict[Any, DAGJob] = {}
            while pending or inflight:
                progress_made = False
                for jid in list(pending.keys()):
                    job = pending[jid]
                    if any(dep in failed for dep in job.depends_on):
                        failed[jid] = "dependency_failed"
                        del pending[jid]
                        progress_made = True
                        continue
                    if all(dep in completed for dep in job.depends_on):
                        slot = acquire_slot(job.gpu_pool)
                        if slot is not None:
                            del pending[jid]
                            fut = pool.submit(run_one, job, slot)
                            inflight[fut] = job
                            progress_made = True

                if inflight:
                    done_fut = next(as_completed(list(inflight.keys())))
                    del inflight[done_fut]
                    jid, ok, err = done_fut.result()
                    if ok:
                        completed.add(jid)
                    else:
                        failed[jid] = err
                elif not progress_made:
                    break

        return {
            "suite_id": self.suite_doc.get("suite_id", self.suite_path.stem),
            "completed_count": len(completed),
            "failed_count": len(failed),
            "failed_jobs": failed,
            "run_root": str(self.run_root),
        }


def export_icml_markdown_tables(
    run_root: str | Path,
    out_md: str | Path | None = None,
    *,
    include_non_publication: bool = False,
) -> str:
    """Aggregates `eval_*.json` across unique `train_seed`s, refusing surrogate/synthetic contamination by default."""
    root = Path(run_root).resolve()
    candidate_reports = sorted({p.resolve() for p in root.rglob("eval*.json")})
    before_prov = Twin26DAGScheduler.snapshot_report_provenance(candidate_reports)
    raw_payloads: dict[Path, str] = {}
    for p in sorted(before_prov.keys()):
        try:
            raw_payloads[p] = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    after_prov = Twin26DAGScheduler.snapshot_report_provenance(sorted(raw_payloads.keys()))

    # Deduplicate by (task_id, policy_id, mode, intervention, train_seed) so paired & causal clean never double-count!
    dedup: dict[tuple[str, str, str, str, int], tuple[float, float]] = {}
    skipped_non_pub = 0

    for p in sorted(raw_payloads.keys()):
        if before_prov[p] != after_prov.get(p):
            continue
        try:
            doc = json.loads(raw_payloads[p])
        except Exception:
            continue
        if doc.get("schema_version") not in ("twin26.eval_report.v1", "twin26.eval_report.v2"):
            continue
        pub_ok = bool(doc.get("publication_eligible", False))
        if not pub_ok and not include_non_publication:
            skipped_non_pub += 1
            continue

        # Infer train_seed from report field or parent `seed_<N>` folder
        t_seed = doc.get("train_seed")
        if t_seed is None:
            parent_name = p.parent.name
            t_seed = int(parent_name.split("_")[-1]) if parent_name.startswith("seed_") else 0
        t_seed_int = int(t_seed)

        for intv, block in doc.get("results_by_intervention", {}).items():
            key = (str(doc["task_id"]), str(doc["policy_id"]), str(doc["mode"]), str(intv), t_seed_int)
            dedup[key] = (float(block["success_rate"]) * 100.0, float(block["mean_progress_score"]) * 100.0)

    grouped: dict[tuple[str, str, str, str], list[tuple[float, float]]] = {}
    for (tid, pid, mode, intv, _seed), val in sorted(dedup.items()):
        grouped.setdefault((tid, pid, mode, intv), []).append(val)

    banner = "INCLUDE_SMOKE" if include_non_publication else "PUBLICATION_STRICT"
    lines = [
        f"# Twin26 Unified Evaluation Summary (`>=224x224`, `chunk=8 / execute=4 @ 30Hz`, `{banner}`)",
        "",
        "| Task | Policy | Mode | Intervention | Seeds | SR (%) | PS (%) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for (tid, pid, mode, intv), vals in sorted(grouped.items()):
        srs = [v[0] for v in vals]
        pss = [v[1] for v in vals]
        sr_m, sr_s = float(np.mean(srs)), float(np.std(srs))
        ps_m, ps_s = float(np.mean(pss)), float(np.std(pss))
        lines.append(
            f"| `{tid}` | `{pid}` | `{mode}` | `{intv}` | {len(vals)} | {sr_m:.1f} ± {sr_s:.1f} | {ps_m:.1f} ± {ps_s:.1f} |"
        )
    md = "\n".join(lines) + "\n"
    if out_md is not None:
        out_p = Path(out_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    return md
