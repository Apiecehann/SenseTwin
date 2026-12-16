#!/usr/bin/env python3
"""One-click CLI for Twin26 Multimodal Baselines, EventMemory+SoftAlign, Causal Interventions & 16-GPU DAG Scheduler."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _cmd_doctor(args: argparse.Namespace) -> int:
    import torch

    from sensetwin.envs.sim2real_bench import all_tasks
    from sensetwin.learning.twin26 import (
        EXTERNAL_FOUNDATION_SPECS,
        TWIN26_POLICIES,
        audit_external_foundation,
    )
    from sensetwin.learning.twin26.scheduler import validate_suite_config
    from sensetwin.learning.twin26.official import blockers
    from sensetwin.paths import CONFIGS_DIR

    suite_dir = CONFIGS_DIR / "twin26"
    try:
        sim_tasks = all_tasks()
        sim26_count = len(sim_tasks)
        sim_backend = "live_sim26_registry"
    except ModuleNotFoundError as exc:
        tasks_doc = json.loads((suite_dir / "tasks_twin26.json").read_text(encoding="utf-8"))
        sim26_count = sum(len(v) for v in tasks_doc.get("tracks", {}).values())
        sim_backend = f"tasks_twin26_json_fallback ({exc.name} not installed on train-only host)"

    ext_audits = [audit_external_foundation(pid) for pid in sorted(EXTERNAL_FOUNDATION_SPECS)]
    validated_suites: list[str] = []
    suite_errors: dict[str, str] = {}
    if suite_dir.is_dir():
        for jf in sorted(suite_dir.glob("*.json")):
            doc = json.loads(jf.read_text(encoding="utf-8"))
            if "policies" in doc and "tasks" in doc:
                try:
                    validate_suite_config(doc)
                    validated_suites.append(jf.name)
                except Exception as exc:
                    suite_errors[jf.name] = str(exc)

    report = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "sim26_tasks_registered": sim26_count,
        "sim26_task_source": sim_backend,
        "twin26_policies_registered": len(TWIN26_POLICIES),
        "external_sources_verified": sum(1 for a in ext_audits if a["source_verified"]),
        "external_sources_total": len(ext_audits),
        "official_recipes_registered": sum(not blockers(pid) for pid in TWIN26_POLICIES),
        "official_preflight": "Use audit-models --strict on the execution host before a formal experiment.",
        "validated_suite_jsons": validated_suites,
        "suite_errors": suite_errors,
        "external_repositories": ext_audits,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.strict_sources and report["external_sources_verified"] < report["external_sources_total"]:
        return 2
    if suite_errors or sim26_count != 26:
        return 2
    return 0


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    from sensetwin.envs.sim2real_bench.catalog import catalog_with_references

    rows = catalog_with_references()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print("Code | Native training ID | Native embodiment | Simulation reference | Reference rig | Equivalence")
    for row in rows:
        ref = row["reference"]
        print(f"{row['code']} | {row['task_id']} | {row['embodiment']} | "
              f"{ref['name']} | {ref['rig']} | {ref['native_equivalence']}")
    return 0


def _cmd_audit_models(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26 import TWIN26_POLICIES
    from sensetwin.learning.twin26.official import audit_policy

    rows = [audit_policy(pid) for pid in (args.policy or sorted(TWIN26_POLICIES))]
    ready = sum(row["official_ready"] for row in rows)
    print(json.dumps({"official_ready": ready, "total": len(rows), "policies": rows}, indent=2))
    return 2 if args.strict and ready != len(rows) else 0


def _cmd_list_policies(_args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26 import TWIN26_POLICIES
    from sensetwin.learning.twin26.official import blockers

    print(f"Twin26 Unified Policy Registry ({len(TWIN26_POLICIES)} policies | >=224x224 | chunk=8 / execute=4 @ 30Hz):")
    for pid, desc in sorted(TWIN26_POLICIES.items(), key=lambda kv: (kv[1].category, kv[0])):
        mods = ",".join(desc.modalities)
        status = "debug only" if desc.external_spec_id is None else ("blocked" if blockers(pid) else "check host")
        print(f"  {pid:24s} | {status:10s} | {desc.category:15s} | {desc.gpu_pool:13s} | {desc.execution_tier:15s} | [{mods}]")
    return 0


def _cmd_verify_data(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26 import verify_twin26_dataset

    ver = verify_twin26_dataset(
        args.dataset,
        split_seed=args.split_seed,
        require_track_modalities=args.require_track_modalities,
        write_lockfiles=True,
    )
    print(json.dumps(ver.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26 import Twin26TrainConfig, train_twin26_policy

    if args.experiment_mode == "official" and (args.hidden_dim is not None or args.pretrained_lift3d):
        raise ValueError("Model width and local encoder overrides are debug only")
    cfg = Twin26TrainConfig(
        policy_id=args.policy,
        dataset_path=str(args.dataset),
        out_dir=str(args.out),
        train_seed=args.seed,
        split_seed=args.split_seed,
        max_steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        hidden_dim=256 if args.hidden_dim is None else args.hidden_dim,
        experiment_mode=args.experiment_mode,
        expected_lock=args.expected_lock,
        log_every_steps=args.log_every,
        device=args.device,
        external_mode=args.external_mode,
        pretrained_lift3d_ckpt=str(args.pretrained_lift3d) if args.pretrained_lift3d else None,
    )
    summary = train_twin26_policy(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26 import (
        LiveBenchmarkEnvAdapter,
        SyntheticBenchEnv,
        Twin26ClosedLoopEvaluator,
        load_twin26_checkpoint,
    )
    from sensetwin.learning.twin26.contracts import CANONICAL_CONTROL_HZ
    from sensetwin.learning.twin26.scheduler import _load_canonical_task_table

    official = args.experiment_mode == "official"
    if official and (args.synthetic_env or args.allow_surrogate):
        raise ValueError("Synthetic and surrogate evaluation require --experiment-mode debug")
    adapter, payload = load_twin26_checkpoint(
        args.checkpoint,
        device=args.device,
        for_inference=True,
        require_official=official,
        allow_external_surrogate=bool(args.allow_surrogate),
    )
    ds_man = payload["dataset_manifest"]
    task_id = args.task or str(ds_man["task_id"])
    robot_mode = str(ds_man["robot_mode"])
    train_seed = int((payload.get("train_config") or {}).get("train_seed", 0))
    execution_backend = str(payload.get("execution_backend", "in_process"))
    ckpt_pub_ok = official and payload.get("publication_eligible") is True
    interventions = [x.strip() for x in args.interventions.split(",") if x.strip()]
    seeds = list(range(args.start_seed, args.start_seed + args.episodes))

    task_meta = _load_canonical_task_table().get(task_id, {})
    eff_handoff = (
        int(args.handoff_step)
        if args.handoff_step is not None
        else int(task_meta.get("handoff_step", 45))
    )
    eff_max_steps = (
        int(args.max_steps)
        if args.max_steps is not None
        else max(eff_handoff + 8, int(round(float(task_meta.get("duration_s", 15.0)) * CANONICAL_CONTROL_HZ)))
    )

    if args.synthetic_env:
        env_factory = lambda: SyntheticBenchEnv(
            task_id=task_id,
            robot_mode=robot_mode,
            max_steps=eff_max_steps,
            handoff_step=eff_handoff,
        )
    else:
        sim_dev = args.device if str(args.device).startswith("cuda") else "cuda:0"
        env_factory = lambda: LiveBenchmarkEnvAdapter.from_task_id(
            task_id,
            width=224,
            height=224,
            tactile_res=(224, 224),
            device=sim_dev,
        )

    evaluator = Twin26ClosedLoopEvaluator(
        env_factory,
        task_id=task_id,
        robot_mode=robot_mode,
        max_steps=eff_max_steps,
        handoff_step=eff_handoff,
        train_seed=train_seed,
        execution_backend=execution_backend,
        checkpoint_publication_eligible=ckpt_pub_ok,
    )

    try:
        report = evaluator.evaluate_suite(
            adapter,
            seeds=seeds,
            mode=args.mode,
            interventions=interventions,
            out_json=args.out,
        )
    finally:
        adapter.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26.scheduler import Twin26DAGScheduler

    sched = Twin26DAGScheduler(
        args.suite,
        run_root=args.run_root,
        dataset_root=args.dataset_root,
        synthetic_eval=bool(args.synthetic_eval),
        experiment_mode=args.experiment_mode,
    )
    print(json.dumps(sched.plan_summary(), indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26.scheduler import Twin26DAGScheduler

    sched = Twin26DAGScheduler(
        args.suite,
        run_root=args.run_root,
        dataset_root=args.dataset_root,
        synthetic_eval=bool(args.synthetic_eval),
        experiment_mode=args.experiment_mode,
    )
    result = sched.execute(
        dry_run=args.dry_run,
        resume=not args.no_resume,
        max_parallel=args.max_parallel,
        allow_ssh=bool(args.allow_ssh),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("failed_count", 0) == 0 else 1


def _cmd_export_tables(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26.scheduler import export_icml_markdown_tables

    md = export_icml_markdown_tables(
        args.run_root,
        out_md=args.out,
        include_non_publication=bool(args.include_smoke),
    )
    print(md)
    return 0


def _cmd_worker_train(args: argparse.Namespace) -> int:
    from sensetwin.learning.twin26.external_bridges import execute_upstream_worker_train

    result = execute_upstream_worker_train(args.job_config)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from sensetwin.learning.twin26 import TWIN26_POLICIES

    ap = argparse.ArgumentParser(
        prog="scripts/twin26.py",
        description="Unified Twin26 Multimodal Baselines, EventMemory+SoftAlign, Causal Interventions & 16-GPU Scheduler.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Audit Twin26 tasks, external checkouts, PyTorch/CUDA, and JSON suites")
    p_doc.add_argument("--strict-sources", action="store_true", help="Exit non-zero if any third_party repo is missing")
    p_doc.set_defaults(func=_cmd_doctor)

    p_tasks = sub.add_parser("list-tasks", help="Compare native IDs with the frozen simulation references")
    p_tasks.add_argument("--json", action="store_true")
    p_tasks.set_defaults(func=_cmd_list_tasks)

    p_ls = sub.add_parser("list-policies", help="List all registered Twin26 small & large baseline adapters")
    p_ls.set_defaults(func=_cmd_list_policies)

    p_audit = sub.add_parser("audit-models", help="Check official code, weight hashes and entrypoints")
    p_audit.add_argument("--policy", action="append", choices=sorted(TWIN26_POLICIES))
    p_audit.add_argument("--strict", action="store_true", help="Fail if any selected policy is blocked")
    p_audit.set_defaults(func=_cmd_audit_models)

    p_ver = sub.add_parser("verify-data", help="Verify >=224x224, SHA-256, ActionLayout round-trip & write splits.json")
    p_ver.add_argument("--dataset", type=Path, required=True)
    p_ver.add_argument("--split-seed", type=int, default=2026)
    p_ver.add_argument("--require-track-modalities", action="store_true")
    p_ver.set_defaults(func=_cmd_verify_data)

    p_tr = sub.add_parser("train", help="Train any Twin26 baseline or EventMemory+SoftAlign model (H=8)")
    p_tr.add_argument("--policy", required=True, choices=sorted(TWIN26_POLICIES))
    p_tr.add_argument("--dataset", type=Path, required=True)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--steps", type=int, default=20000)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--hidden-dim", type=int, default=None, help="Local debug implementations only")
    p_tr.add_argument("--expected-lock", help=argparse.SUPPRESS)
    p_tr.add_argument("--log-every", "--val-every", type=int, default=1000, help="Training loss logging interval")
    p_tr.add_argument("--seed", type=int, default=0, help="Model init & shuffle seed (decoupled from --split-seed)")
    p_tr.add_argument("--split-seed", type=int, default=2026, help="Legacy manifest metadata. All demonstrations are used.")
    p_tr.add_argument("--device", default=None)
    p_tr.add_argument(
        "--external-mode",
        choices=("real", "prepare_only", "smoke_surrogate"),
        default="real",
        help="External foundation mode: 'real' (strict upstream runner), 'prepare_only', or 'smoke_surrogate'",
    )
    p_tr.add_argument("--pretrained-lift3d", type=Path, default=None, help="Pretrained Lift3D backbone weights path")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a Twin26 checkpoint (full_episode / paired_contact_start / interventions)")
    p_ev.add_argument("--checkpoint", type=Path, required=True)
    p_ev.add_argument("--task", default=None)
    p_ev.add_argument("--mode", choices=("full_episode", "paired_contact_start"), default="full_episode")
    p_ev.add_argument("--interventions", default="clean", help="Comma-separated list from CAUSAL_INTERVENTIONS")
    p_ev.add_argument("--episodes", type=int, default=50)
    p_ev.add_argument("--start-seed", type=int, default=10000)
    p_ev.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Episode step budget; defaults to task duration_s * 30 Hz from tasks_twin26.json",
    )
    p_ev.add_argument(
        "--handoff-step",
        type=int,
        default=None,
        help="Paired contact-start handoff step; defaults to task handoff_step from tasks_twin26.json",
    )
    p_ev.add_argument("--device", default=None)
    p_ev.add_argument("--synthetic-env", action="store_true", help="Run on deterministic >=224x224 SyntheticBenchEnv")
    p_ev.add_argument("--allow-surrogate", action="store_true", help="Explicitly allow non-publication smoke surrogate")
    p_ev.add_argument("--out", type=Path, default=None)
    p_ev.set_defaults(func=_cmd_eval)

    p_pl = sub.add_parser("plan", help="Compile & preview 16-GPU DAG schedule for a Twin26 JSON suite")
    p_pl.add_argument("--suite", type=Path, required=True)
    p_pl.add_argument("--run-root", type=Path, default=None)
    p_pl.add_argument("--dataset-root", type=Path, default=None)
    p_pl.add_argument("--synthetic-eval", action="store_true")
    p_pl.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run", help="Execute a Twin26 JSON experiment suite across the 16-GPU dual-pool cluster")
    p_run.add_argument("--suite", type=Path, required=True)
    p_run.add_argument("--run-root", type=Path, default=None)
    p_run.add_argument("--dataset-root", type=Path, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--no-resume", action="store_true")
    p_run.add_argument("--max-parallel", type=int, default=None)
    p_run.add_argument("--synthetic-eval", action="store_true")
    p_run.add_argument("--allow-ssh", action="store_true", help="Authorize remote SSH dispatch to non-localhost cluster pools")
    p_run.set_defaults(func=_cmd_run)

    p_tb = sub.add_parser("export-tables", help="Export aggregated mean±std ICML Markdown tables from a run root")
    p_tb.add_argument("--run-root", type=Path, required=True)
    p_tb.add_argument("--out", type=Path, default=None)
    p_tb.add_argument("--include-smoke", action="store_true", help="Include non-publication synthetic/surrogate smoke runs")
    p_tb.set_defaults(func=_cmd_export_tables)

    p_wk = sub.add_parser("worker-train", help="Isolated external foundation worker entrypoint")
    p_wk.add_argument("--job-config", type=Path, required=True)
    p_wk.set_defaults(func=_cmd_worker_train)

    for command in (p_tr, p_ev, p_pl, p_run):
        command.add_argument(
            "--experiment-mode", choices=("official", "debug"),
            default=None if command in (p_pl, p_run) else "official",
            help="Official upstream models by default. Debug output is never publication eligible.",
        )
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "device") and args.device is None:
        import torch

        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
