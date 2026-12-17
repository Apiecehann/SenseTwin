"""Run full episodes and contact handoffs, then aggregate outcomes."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from sensetwin.envs.sim2real_bench.catalog import infer_track_from_task_id
from sensetwin.learning.twin26.official import verified_evidence
from sensetwin.learning.twin26.adapter import UnifiedTwin26PolicyAdapter
from sensetwin.learning.twin26.contracts import (
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.evaluation.environments import (
    LiveBenchmarkEnvAdapter as LiveBenchmarkEnvAdapter,
    SyntheticBenchEnv as SyntheticBenchEnv,
)
from sensetwin.learning.twin26.evaluation.physics import (
    TaskPhysicsMonitor as TaskPhysicsMonitor,
)
from sensetwin.learning.twin26.evaluation.strata import (
    extract_episode_causal_stratum as extract_episode_causal_stratum,
    validate_donor_strata_coverage as validate_donor_strata_coverage,
)
from sensetwin.learning.twin26.event_memory import (
    CAUSAL_INTERVENTIONS,
    StreamingEventBank,
)


@dataclass(frozen=True, slots=True)
class HandoffFingerprint:
    """Physical & sensory state digest recorded at `handoff_step` during `paired_contact_start` rollouts."""

    episode_seed: int
    handoff_step: int
    robot_state: np.ndarray
    object_poses: np.ndarray
    history_digest: str

    def compare(
        self,
        other: "HandoffFingerprint",
        *,
        qpos_atol: float = 1e-4,
        pose_atol: float = 1e-4,
    ) -> tuple[bool, dict[str, Any]]:
        if self.episode_seed != other.episode_seed or self.handoff_step != other.handoff_step:
            return False, {"matched": False, "reason": "seed_or_step_mismatch"}
        q_err = float(np.max(np.abs(self.robot_state - other.robot_state))) if self.robot_state.size else 0.0
        p_err = float(np.max(np.abs(self.object_poses - other.object_poses))) if self.object_poses.size else 0.0
        hist_ok = self.history_digest == other.history_digest
        matched = (q_err <= qpos_atol) and (p_err <= pose_atol) and hist_ok
        return matched, {
            "matched": matched,
            "max_qpos_err_rad": q_err,
            "max_object_pose_err_m": p_err,
            "history_digest_matched": hist_ok,
        }


def compute_event_bank_digest(bank: StreamingEventBank) -> str:
    h = hashlib.sha256()
    for a in bank._audio_raw:
        h.update(np.ascontiguousarray(np.round(a, 5)).tobytes())
    for t in bank._tactile_raw:
        h.update(np.ascontiguousarray(np.round(t, 5)).tobytes())
    return h.hexdigest()[:24]


class Twin26ClosedLoopEvaluator:
    """Runs `full_episode` and `paired_contact_start` evaluations with strict `HandoffFingerprint` exclusion."""

    def __init__(
        self,
        env_factory: Callable[[], Any],
        *,
        task_id: str,
        robot_mode: str,
        max_steps: int,
        handoff_step: int = 8,
        train_seed: int = 0,
        execution_backend: str = "in_process",
        checkpoint_publication_eligible: bool = False,
    ) -> None:
        self.env_factory = env_factory
        self.task_id = task_id
        self.robot_mode = robot_mode
        self.codec = codec_for_robot_mode(robot_mode)
        self.max_steps = int(max_steps)
        self.handoff_step = int(handoff_step)
        self.train_seed = int(train_seed)
        self.execution_backend = execution_backend
        self.checkpoint_publication_eligible = bool(checkpoint_publication_eligible)

    def _capture_fingerprint(
        self,
        obs: Mapping[str, Any],
        bank: StreamingEventBank,
        *,
        seed: int,
        step: int,
        geometry_digest: str | None = None,
    ) -> HandoffFingerprint:
        if "object_poses" not in obs or obs["object_poses"] is None:
            raise ValueError("paired_contact_start requires explicit physical 'object_poses' in observation")
        st = np.asarray(self.codec.sim_state_to_policy_state(np.asarray(obs["state"], dtype=np.float32)), dtype=np.float32)
        obj = np.asarray(obs["object_poses"], dtype=np.float32)
        if obj.size == 0:
            raise ValueError("paired_contact_start requires non-empty 'object_poses' for HandoffFingerprint")
        return HandoffFingerprint(
            episode_seed=int(seed),
            handoff_step=int(step),
            robot_state=st.copy(),
            object_poses=obj.copy(),
            history_digest=geometry_digest or compute_event_bank_digest(bank),
        )

    def run_single_episode(
        self,
        adapter: UnifiedTwin26PolicyAdapter,
        *,
        seed: int,
        mode: str = "full_episode",
        intervention: str = "clean",
        reference_fingerprint: HandoffFingerprint | None = None,
        donor_mel_frames: list[np.ndarray] | None = None,
        donor_tac_frames: list[np.ndarray] | None = None,
        donor_tac_raw_frames: list[np.ndarray] | None = None,
        donor_tac_descs: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        if mode not in ("full_episode", "paired_contact_start"):
            raise ValueError(f"mode must be 'full_episode' or 'paired_contact_start'; got {mode!r}")
        if intervention not in CAUSAL_INTERVENTIONS:
            raise ValueError(f"Unknown intervention {intervention!r}")

        geometry_only = infer_track_from_task_id(self.task_id) == "geometric"
        if geometry_only and intervention != "clean":
            raise ValueError("Audio and touch interventions are disabled for the 3D series")
        env = self.env_factory()
        is_synthetic = bool(getattr(env, "IS_SYNTHETIC", False))
        try:
            monitor = TaskPhysicsMonitor(self.task_id)
            obs = env.reset(seed=int(seed))
            monitor.install_and_init(env)
            variant_id = int(obs.get("variant_id", 0))
            causal_stratum = str(
                obs.get("causal_stratum")
                or extract_episode_causal_stratum(self.task_id, variant_id, obs.get("ep_params"), obs.get("object_poses"))
            )

            prefix_bank = StreamingEventBank(
                history_steps=72,
                num_tactile_pads=len(self.codec.tactile_pads),
                intervention="clean",
                seed=seed,
            )
            geometry_history = hashlib.sha256()

            def record_prefix(frame):
                if geometry_only:
                    for value in (frame["state"], frame["pointcloud"], *(
                        frame["images"][name] for name in sorted(frame["images"])
                    )):
                        geometry_history.update(np.ascontiguousarray(value).tobytes())
                else:
                    mel_arr = np.asarray(frame["audio_mel"], dtype=np.float32)
                    mel2d = mel_arr[:, :, 0] if mel_arr.ndim == 3 else mel_arr
                    prefix_bank.push_tick(mel2d, np.asarray(frame["tactile"], dtype=np.uint8))

            adapter.reset(seed=seed, geometry_only=geometry_only)
            adapter.event_bank.intervention = intervention
            if donor_mel_frames is not None:
                adapter.attach_raw_swap_donors(
                    donor_mel_frames,
                    donor_tac_frames,
                    donor_tac_descs,
                    donor_tac_raw_frames=donor_tac_raw_frames,
                )

            step = 0
            done = False
            info: dict[str, Any] = {}
            fingerprint: HandoffFingerprint | None = None
            handoff_match_report: dict[str, Any] | None = None
            latencies_ms: list[float] = []

            if mode == "paired_contact_start":
                while step < min(self.handoff_step, self.max_steps) and not done:
                    record_prefix(obs)
                    adapter.observe_tick(obs, update_event_bank=False, notify_worker=False)
                    obs, done, info = env.step_expert()
                    step += 1

                record_prefix(obs)
                fingerprint = self._capture_fingerprint(
                    obs, prefix_bank, seed=seed, step=step,
                    geometry_digest=geometry_history.hexdigest()[:24] if geometry_only else None,
                )

                if reference_fingerprint is not None:
                    _, handoff_match_report = reference_fingerprint.compare(fingerprint)
                else:
                    handoff_match_report = {"matched": True, "is_reference": True}

                forked_bank = prefix_bank.clone(intervention=intervention, seed=seed)
                adapter.executor.clear()
                adapter.event_bank = forked_bank
                if donor_mel_frames is not None:
                    adapter.attach_raw_swap_donors(
                        donor_mel_frames,
                        donor_tac_frames,
                        donor_tac_descs,
                        donor_tac_raw_frames=donor_tac_raw_frames,
                    )

            while not done and step < self.max_steps:
                if not (mode == "paired_contact_start" and step == self.handoff_step):
                    adapter.observe_tick(obs, update_event_bank=True, notify_worker=True)
                else:
                    adapter.observe_tick(obs, update_event_bank=False, notify_worker=True)

                monitor.observe_policy_step(env, step, obs)
                t0 = time.perf_counter()
                act = adapter.act_step(sample_seed=seed * 100 + step, return_sim_target=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, done, info = env.step(act)
                step += 1

            success = bool(info.get("success", False))
            ps = monitor.compute_progress_score(success, info)
            return {
                "seed": int(seed),
                "variant_id": variant_id,
                "causal_stratum": causal_stratum,
                "mode": mode,
                "intervention": intervention,
                "is_synthetic_env": is_synthetic,
                "steps": step,
                "success": success,
                "progress_score": round(ps, 4),
                "replans": int(adapter.replan_count),
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "mean_step_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
                "p95_step_latency_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 3),
                "fingerprint": fingerprint,
                "handoff_match": handoff_match_report,
                "recorded_mel_frames": [m.copy() for m in adapter._mel_ring],
                "recorded_tac_frames": [tf.copy() for tf in adapter._tac_ring],
                "recorded_tac_raw_frames": [tr.copy() for tr in adapter._tac_raw_ring],
                "recorded_tactile_descs": [t.copy() for t in adapter.event_bank._tactile_raw],
            }
        finally:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()

    def evaluate_suite(
        self,
        adapter: UnifiedTwin26PolicyAdapter,
        *,
        seeds: Sequence[int] = (10000, 10001, 10002, 10003),
        mode: str = "full_episode",
        interventions: Sequence[str] = ("clean",),
        reference_fingerprints: Mapping[int, HandoffFingerprint] | None = None,
        out_json: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluates across seeds & interventions, ALWAYS executing `'clean'` first and excluding mismatched handoffs."""
        per_intervention: dict[str, Any] = {}
        ref_fps: dict[int, HandoffFingerprint] = dict(reference_fingerprints or {})
        clean_histories: list[dict[str, Any]] = []
        any_synthetic = False

        ordered_interventions = list(dict.fromkeys(["clean", *interventions]))

        for intv in ordered_interventions:
            all_trials: list[dict[str, Any]] = []
            matched_trials: list[dict[str, Any]] = []
            mismatches = 0

            for idx, s in enumerate(seeds):
                donor_mel = None
                donor_tac_f = None
                donor_tac_raw_f = None
                donor_tac_d = None
                if intv in ("swap_same", "swap_mismatch"):
                    cur_hist = next((h for h in clean_histories if h["seed"] == int(s)), None)
                    if cur_hist is None:
                        raise RuntimeError(f"Missing clean reference history for seed={s} before {intv}")
                    cur_stratum = cur_hist["causal_stratum"]
                    candidates = [
                        h
                        for h in clean_histories
                        if (
                            (h["causal_stratum"] == cur_stratum)
                            if intv == "swap_same"
                            else (h["causal_stratum"] != cur_stratum)
                        )
                        and h["seed"] != int(s)
                    ]
                    if not candidates:
                        req_desc = (
                            f"another evaluated seed sharing causal_stratum={cur_stratum!r}"
                            if intv == "swap_same"
                            else f"another evaluated seed with causal_stratum != {cur_stratum!r}"
                        )
                        raise ValueError(
                            f"Causal intervention {intv!r} on seed={s} requires {req_desc}; "
                            "refusing arbitrary donor fallback"
                        )
                    donor = candidates[idx % len(candidates)]
                    donor_mel = donor["recorded_mel_frames"]
                    donor_tac_f = donor["recorded_tac_frames"]
                    donor_tac_raw_f = donor["recorded_tac_raw_frames"]
                    donor_tac_d = donor["recorded_tactile_descs"]

                res = self.run_single_episode(
                    adapter,
                    seed=int(s),
                    mode=mode,
                    intervention=intv,
                    reference_fingerprint=ref_fps.get(int(s)),
                    donor_mel_frames=donor_mel,
                    donor_tac_frames=donor_tac_f,
                    donor_tac_raw_frames=donor_tac_raw_f,
                    donor_tac_descs=donor_tac_d,
                )
                any_synthetic = any_synthetic or bool(res["is_synthetic_env"])

                if intv == "clean":
                    if res["fingerprint"] is not None and int(s) not in ref_fps:
                        ref_fps[int(s)] = res["fingerprint"]
                    clean_histories.append(res)

                is_matched = True
                if mode == "paired_contact_start" and res["handoff_match"] is not None:
                    is_matched = bool(res["handoff_match"]["matched"])
                    if not is_matched:
                        mismatches += 1

                clean_trial = {
                    k: v
                    for k, v in res.items()
                    if k
                    not in (
                        "fingerprint",
                        "recorded_mel_frames",
                        "recorded_tac_frames",
                        "recorded_tac_raw_frames",
                        "recorded_tactile_descs",
                    )
                }
                clean_trial["paired_valid"] = is_matched
                all_trials.append(clean_trial)
                if is_matched:
                    matched_trials.append(clean_trial)

            if intv == "clean" and any(x in ordered_interventions for x in ("swap_same", "swap_mismatch")):
                validate_donor_strata_coverage(
                    {int(h["seed"]): str(h["causal_stratum"]) for h in clean_histories},
                    ordered_interventions,
                )

            if intv not in interventions:
                continue

            sr = float(np.mean([1.0 if tr["success"] else 0.0 for tr in matched_trials])) if matched_trials else 0.0
            ps = float(np.mean([tr["progress_score"] for tr in matched_trials])) if matched_trials else 0.0
            per_intervention[intv] = {
                "episodes_attempted": len(all_trials),
                "paired_matched_episodes": len(matched_trials),
                "unpaired_excluded_episodes": mismatches,
                "handoff_mismatches": mismatches,
                "pairing_coverage_rate": (
                    round(len(matched_trials) / max(1, len(all_trials)), 4)
                    if mode == "paired_contact_start"
                    else 1.0
                ),
                "success_rate": round(sr, 4),
                "mean_progress_score": round(ps, 4),
                "trials": all_trials,
            }

        eval_backend = "synthetic" if any_synthetic else "live_benchmark_env"
        evidence = getattr(adapter, "official_evidence", None)
        pub_eligible = (
            self.checkpoint_publication_eligible
            and eval_backend == "live_benchmark_env"
            and self.execution_backend == "external_real"
            and verified_evidence(adapter.descriptor.policy_id, evidence)
            and evidence["train_seed"] == self.train_seed
            and evidence["task_id"] == self.task_id
            and bool(len(seeds))
        )

        report = {
            "schema_version": "twin26.eval_report.v2",
            "task_id": self.task_id,
            "robot_mode": self.robot_mode,
            "policy_id": adapter.descriptor.policy_id,
            "display_name": adapter.descriptor.display_name,
            "train_seed": self.train_seed,
            "mode": mode,
            "eval_backend": eval_backend,
            "execution_backend": self.execution_backend,
            "publication_eligible": bool(pub_eligible),
            "experiment_mode": "official" if pub_eligible else "debug",
            "official_evidence": evidence if pub_eligible else None,
            "contracts": {
                "min_resolution_px": MIN_RESOLUTION_PX,
                "chunk_size": 8,
                "execute_steps": 4,
                "control_hz": 30,
                "replan_hz": 7.5,
            },
            "results_by_intervention": per_intervention,
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
