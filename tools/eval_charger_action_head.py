"""Evaluate a stopped ChargerSocket head on the shared independent test layouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.charger_ddim import write_json


@contextmanager
def evaluation_lock():
    """Serialize parent evaluators sharing the repository's RTX simulator."""
    import fcntl
    path = ROOT / 'temp/charger-action-head-evaluation.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        print('Waiting for the shared ChargerSocket evaluation slot', flush=True)
        fcntl.flock(stream, fcntl.LOCK_EX)
        print('Acquired the shared ChargerSocket evaluation slot', flush=True)
        yield


def checked(command, log):
    with log.open("w") as stream:
        subprocess.run([sys.executable, "-u", *map(str, command)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, env=os.environ)


def completed_run(output):
    runs = []
    for summary in output.rglob("summary.json"):
        info = json.loads(summary.read_text())
        if "successes" in info and (summary.parent / "recording.rrd").is_file():
            runs.append(summary.parent)
    if len(runs) > 1:
        raise RuntimeError(f"Multiple completed recordings under {output}")
    return runs[0] if runs else None


def _effective_latch(args):
    if not getattr(args, "grip_hold_latch", False):
        return False
    import yaml
    cfg_path = args.model_run / "training.yml"
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text())
        if cfg.get("spatial_neck") == "unfrozen_dinov3_hybrid":
            return False
    return True


def run_one(args, task, output, seed, expert=False):
    checkpoint = args.checkpoint or args.model_run / "policy.pt"
    replan_steps = getattr(args, "replan_steps", None)
    use_latch = _effective_latch(args)
    identity = dict(seed=seed, task_sha256=hashlib.sha256(task.read_bytes()).hexdigest(),
                    max_steps=args.max_steps, expert=expert)
    if not expert:
        if replan_steps is not None:
            identity["replan_steps"] = replan_steps
        identity.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        image_transport=args.image_transport, ode_discrete_gripper=args.ode_discrete_gripper,
                        adapter_sha256=hashlib.sha256((ROOT / "policy/charger_action_heads.py").read_bytes()).hexdigest())
        if use_latch:
            identity["grip_hold_latch"] = True
    marker = output / "evaluation-inputs.json"
    existing = completed_run(output)
    if existing is not None:
        if not marker.exists() or json.loads(marker.read_text()) != identity:
            raise ValueError(f"Existing evaluation inputs differ or are unrecorded: use a fresh output, {output}")
        return existing
    output.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(identity, indent=2))
    command = ["tools/eval_charger_action_head.py", "--child", "--model-run", args.model_run,
               "--tests", args.tests, "--task", task, "--output", output, "--seed", seed,
               "--max-steps", args.max_steps, "--device", args.device]
    if expert:
        command.append("--expert")
    else:
        command.extend(["--checkpoint", checkpoint, "--image-transport", args.image_transport])
        if replan_steps is not None:
            command.extend(["--replan-steps", str(replan_steps)])
        if args.ode_discrete_gripper:
            command.append("--ode-discrete-gripper")
        if use_latch:
            command.append("--grip-hold-latch")
    log = output.parent / (output.name + ".log")
    for attempt in range(3):
        try:
            checked(command, log)
        except subprocess.CalledProcessError:
            errors = log.read_text(errors="replace")
            if attempt == 2 or "RuntimeError: the ovrtx step" not in errors or "did not complete" not in errors:
                raise
            archived = output.with_name(f"{output.name}-render-timeout-{attempt + 1}")
            if output.exists():
                output.rename(archived)
            else:
                archived.mkdir()
            log.rename(archived / log.name)
            output.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(identity, indent=2))
            print(f"Retrying camera timeout for seed {seed}. Log archived in {archived}.", flush=True)
            continue
        result = completed_run(output)
        if result is None:
            raise RuntimeError(f"No completed recording under {output}; see {log}")
        return result


def child(args):
    import control
    import torch
    import yaml

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    config = yaml.safe_load((args.model_run / "training.yml").read_text())
    controller = "charger_insertion"
    if not args.expert:
        sys.path.insert(0, str((args.model_run / ("ODE-POLICY-" + config["upstream_commit"])).resolve()))
        from policy.charger_action_heads import ChargerActionController
        controller = "charger_new_head"
        checkpoint = args.checkpoint or args.model_run / "policy.pt"
        transport = None if args.image_transport == "checkpoint" else dict(encoding=args.image_transport)
        use_latch = _effective_latch(args)
        control.register_controller(controller, lambda: ChargerActionController(
            checkpoint, args.device, args.seed, ode_discrete_gripper=args.ode_discrete_gripper,
            grip_hold_latch=use_latch,
            image_transport=transport, replan_steps=args.replan_steps))
    from tools.run_task import main as run_task
    return run_task(["--task-config", str(args.task), "--controller", controller, "--mode", "eval",
                     "--num-envs", "1", "--episodes", "1", "--max-steps", str(args.max_steps),
                     "--seed", str(args.seed), "--device", args.device, "--physics-preset", "precise",
                     "--camera", "--video", "--video-env", "all", "--view", "none", "--deps", "off",
                     "--diagnostics", "force", "--run-root", str(args.output), "--tag", controller])


def expert_reference_directory(path):
    """Keep historical references valid while exporting a clean logical path."""
    path = Path(path)
    clean = path.with_name(path.name.rstrip('\r'))
    legacy = clean.with_name(clean.name + '\r')
    if legacy.is_dir():
        if not os.path.lexists(clean):
            try:
                clean.symlink_to(legacy.name, target_is_directory=True)
            except FileExistsError:
                pass
        if not clean.samefile(legacy):
            raise ValueError(f'Ambiguous clean and legacy expert references: {clean!s}')
    if not clean.is_dir():
        raise FileNotFoundError(clean)
    return clean


def evaluate(args):
    import numpy as np
    import yaml

    config = yaml.safe_load((args.model_run / "training.yml").read_text())
    assert (args.checkpoint or args.model_run / "policy.pt").is_file()
    base = yaml.safe_load((args.task or ROOT / config["task_config"]).read_text())
    by_seating = base.get("charger_success_by_seating", False)
    test_output = args.test_output or args.model_run / "test"
    dataset_roots = [config["dataset_root"]]
    for extra_spec in [*config.get("combined_datasets", []), *config.get("combined_spatial_caches", [])]:
        if extra_spec["dataset_root"] not in dataset_roots:
            dataset_roots.append(extra_spec["dataset_root"])
    training_layouts = set()
    training_seeds = set()
    for ds_root in dataset_roots:
        data = json.loads((ROOT / ds_root / "audit.json").read_text())
        for item in data["episodes"]:
            training_seeds.add(item["seed"])
            layout = yaml.safe_load(Path(item["task"]).read_text())
            training_layouts.add(tuple(layout["initial_xy"]) + (layout["initial_yaw"],))
    expert_root = expert_reference_directory(args.expert_reference) if args.expert_reference is not None else None
    results = []
    first_seed = args.first_seed if args.first_seed is not None else config["test_seed"]
    episodes = args.episodes if args.episodes is not None else config["test_episodes"]
    for seed in range(first_seed, first_seed + episodes):
        assert seed not in training_seeds
        shared = args.tests / f"seed-{seed}"
        sheet = shared / "task.yml"
        if args.read_layouts:
            task = yaml.safe_load(sheet.read_text())
            if task.get('charger_success_by_seating',False) != by_seating:
                raise ValueError('Layout and benchmark use different success criteria')
        else:
            rng = np.random.default_rng(seed)
            task = dict(base, initial_xy=([.43, -.17] + rng.uniform(-.015, .015, 2)).tolist(),
                        support_xy=[.42, .14], initial_yaw=float(rng.uniform(-5., 5.)))
            shared.mkdir(parents=True, exist_ok=True)
            dump = yaml.safe_dump(task, sort_keys=False)
            if sheet.exists():
                assert sheet.read_text() == dump
            else:
                sheet.write_text(dump)
        assert tuple(task["initial_xy"]) + (task["initial_yaw"],) not in training_layouts
        attempt = test_output / f"seed-{seed}"
        attempt.mkdir(parents=True, exist_ok=True)
        model = run_one(args, sheet, attempt / "model", seed)
        actual_config = json.loads((model / "config.json").read_text())
        assert actual_config.get("charger_success_by_seating", False) == by_seating
        info = json.loads((model / "summary.json").read_text())
        results.append(dict(seed=seed, initial_xy=task["initial_xy"], initial_yaw=task["initial_yaw"],
                            success=bool(info["successes"]), model=str(model)))
        write_json(test_output / "progress.json", results)
        if not list((attempt / "videos").glob("*.mp4")):
            checked(["tools/video_from_recording.py", model, "--per-episode", "--out", attempt / "videos",
                     "--views", "scene,wrist", "--no-panel"], attempt / "video.log")
        expert = None
        if expert_root is not None:
            previous = expert_root / shared.name
            previous_sheet = yaml.safe_load((previous / "task.yml").read_text())
            assert {k: v for k, v in task.items() if k != "charger_success_by_seating"} == {
                k: v for k, v in previous_sheet.items() if k != "charger_success_by_seating"
            }
            expert = completed_run(previous / "expert")
        if expert is None:
            expert = run_one(args, sheet, (attempt if args.read_layouts else shared) / "expert", seed, expert=True)
        compare = attempt / "trajectory"
        checked(["tools/compare_charger_scene.py", "--expert", expert, "--model", model,
                 "--output", compare, "--seed", seed], attempt / "scene-overlay.log")
        checked(["tools/compare_charger_wrist.py", "--comparison", compare / "comparison.json"],
                attempt / "wrist-overlay.log")
        for view in ("scene", "wrist"):
            assert (compare / f"model-{view}-overlay.mp4").stat().st_size > 0
        results[-1]["expert"] = str(expert)
        results[-1]["trajectory"] = str(compare)
        write_json(test_output / "progress.json", results)
    successes = sum(row["success"] for row in results)
    summary_payload = dict(episodes=len(results), successes=successes, success_rate=successes / len(results),
                           charger_success_by_seating=by_seating, ode_discrete_gripper=args.ode_discrete_gripper,
                           replan_steps=args.replan_steps or config["execute_steps"], results=results)
    if _effective_latch(args):
        summary_payload["grip_hold_latch"] = True
    write_json(test_output / "summary.json", summary_payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--read-layouts',action=argparse.BooleanOptionalAction,default=False,help='Require existing read-only layout sheets')
    parser.add_argument('--first-seed',type=int,help='Override the first benchmark seed')
    parser.add_argument('--episodes',type=int,help='Override the number of test layouts')
    parser.add_argument("--model-run", type=Path, required=True, help="Model configuration and pinned reference directory")
    parser.add_argument("--tests", type=Path, required=True, help="Shared layout and expert-reference directory")
    parser.add_argument("--expert-reference", type=Path, help="Existing expert recordings for matching test layouts")
    parser.add_argument("--test-output", type=Path, help="Write evaluation results to a separate directory")
    parser.add_argument("--ode-discrete-gripper", action="store_true", help="Send the official ODE open/close command")
    parser.add_argument("--grip-hold-latch", action="store_true", help="Preserve closing ramp then latch at -1 until >= +0.8 release")
    parser.add_argument("--image-transport", choices=("checkpoint", "raw", "jpeg"), default="checkpoint",
                        help="Live image encoding; checkpoint settings default to recording JPEG for legacy heads")
    parser.add_argument("--device", default="cuda:0", help="Torch and simulator device")
    parser.add_argument("--replan-steps", type=int, help="Executed control steps per plan (defaults to trained horizon)")
    parser.add_argument("--max-steps", type=int, default=3000, help="Maximum control steps per episode")
    parser.add_argument("--child", action="store_true", help="Run one simulator process")
    parser.add_argument("--expert", action="store_true", help="Use the expert in the child process")
    parser.add_argument("--checkpoint", type=Path, help="Override model-run/policy.pt")
    parser.add_argument("--task", type=Path, help="Override configured task or specify child task")
    parser.add_argument("--output", type=Path, help="Child output directory")
    parser.add_argument("--seed", type=int, help="Child episode seed")
    args = parser.parse_args()
    if args.ode_discrete_gripper and not args.child:
        if args.test_output is None or args.test_output.resolve() == (args.model_run / "test").resolve():
            parser.error("--ode-discrete-gripper requires a separate --test-output")
    os.environ.update(OMP_NUM_THREADS="4", PXR_WORK_THREAD_LIMIT="1", TORCH_CUDNN_V8_API_DISABLED="1",
                      HF_HOME=str(ROOT / "models/huggingface"), HF_HUB_OFFLINE="1")
    if args.child:
        return child(args)
    with evaluation_lock():
        return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
