"""Run one current expert in an isolated process, retaining its original verdict."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from sensetwin.paths import REPO_ROOT
from .multimodal.cabinet import GRIP_VARIANTS
from .multimodal.arm_pilots import PILOTS, TOOLS
from .catalog import TASKS_PATH, load_native_tasks
from .sim26_registry import resolve_task

LOCK = TASKS_PATH.with_name("task_files.lock.json")
WORKER = Path(__file__).with_name("expert_worker.py")
NATIVE = {"D01", "D02", "D03", "D04", "D06"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bundle_root(root=None):
    path = root or os.environ.get("SENSETWIN_TASK_ROOT")
    if not path:
        raise ValueError("Set SENSETWIN_TASK_ROOT or supply --root to point to the prepared task bundle")
    return Path(path).resolve(strict=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def group(code):
    if code in NATIVE:
        return "native"
    return {"D": "geometry", "A": "audio", "T": "team", "O": "team"}[code[0]]


def verify(root, groups):
    files = read(LOCK)
    errors = []
    checked = {}
    for name, source in files.items():
        section = name.split("/")[0]
        if section not in groups:
            continue
        path = root / name
        if not path.is_file() or digest(path) != source[-1]:
            errors.append(name)
        checked[section] = checked.get(section, 0) + 1
    if errors or set(checked) != set(groups):
        raise ValueError(f"Missing or changed task inputs in {groups}: {errors[:10]}")
    return checked


def environment(root, paths):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in paths)
    return env


def invoke(script, args, cwd, env, output, filename="expert.log"):
    with (output / filename).open("w", encoding="utf-8") as log:
        run = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                             cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f"Expert exited with {run.returncode}. See {output / filename}")


def audio(task, case, root, output):
    home = root / "audio"
    script = home / "Twin26-Team-20261213/audio-collection-1216/simulate.py"
    index = int(task.code[1:])
    env = environment(root, [root / "libs"])
    env.update(TEMP=str(home / "temp"), TMP=str(home / "temp"), LOCALAPPDATA=str(home))
    invoke(script, [index, output, case], home, env, output)
    record = read(output / task.code / f"{case:03d}" / "done.json")
    spec = load_native_tasks()[task.task_id]
    if (record["build"], record["source"], record["task"], record["case"]) != (
        spec["build"], task.version, task.code, case
    ):
        raise ValueError("Audio build or case mismatch")
    return record["passed"]


def mechanical(task, case, root, output):
    code = task.code
    cwd = root / "team/tasks" / code / task.version
    paths = [root / "libs", cwd]
    if code == "T03":
        paths.append(root / "mj340")
    if code == "O02":
        paths.extend([root / "mj337", cwd.parent / "dimm-v2"])
    if code == "O03":
        paths.extend([cwd.parent / "fm-v5", cwd.parent / "fm-v5/sim_source"])
    env = environment(root, paths)
    env["PYTHONSAFEPATH"] = "1"
    runtime = os.environ.get("SENSETWIN_T01_RUNTIME") if code == "T01" else None
    if runtime:
        from .multimodal.chip_runtime import produce
        produce(runtime, WORKER, case, cwd, output)
    else:
        invoke(WORKER, [code, case, output], cwd, env, output)
    return read(output / "metrics.json")["passed"]


def physics(task, case, root, output, workspace):
    # The pinned experts write their state next to their own code.
    # A private copy prevents stale .ready files and cross-process reuse.
    home = copy_inputs("geometry", root, workspace)
    base = home / "kit/baseline/Twin26-20261215-r1/files/tasks"
    (base / "D05/rose-ABC").symlink_to("rose-355", target_is_directory=True)
    (home / "kit/tasks/D06").symlink_to(base / "D06", target_is_directory=True)
    code = task.code
    mj = "mj340" if code == "D05" else "mj337"
    env = environment(root, [root / "libs", root / mj])
    invoke(home / "physics.py", [code, case, case + 1], home, env, output)
    states = home / "states" / code
    ready = read(states / f"{case:03d}.ready")
    key = ready["key"]
    score = read(states / f"{key}-score.json")
    if score["seed"] != ready["seed"] or not (states / f"{key}.npz").is_file():
        raise ValueError("Incomplete trajectory or mismatched seed")
    shutil.move(str(states), output / "states")
    return score["accepted"]


def copy_inputs(section, root, workspace):
    """Only copy locked inputs. Some upstream programs keep caches beside their code."""
    for relative in read(LOCK):
        path = Path(relative)
        if path.parts[0] != section:
            continue
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    return workspace / section


def native(task, case, root, output, workspace, *, collect=False):
    home = copy_inputs("native", root, workspace)
    source = home / "geometry"
    code = task.code
    env = environment(root, [REPO_ROOT])
    env["SENSETWIN_NATIVE_TASK"] = code
    env.setdefault("SENSETWIN_OVRTX_CAMERA_SPP", "0")
    env.pop("SENSETWIN_D04_GRIP_PILOT", None)
    if collect and code == "D04":
        if os.getenv("SENSETWIN_D04_GRIP_PILOT") in GRIP_VARIANTS:
            env["SENSETWIN_D04_GRIP_PILOT"] = os.environ["SENSETWIN_D04_GRIP_PILOT"]
    if collect:
        from .multimodal.studio import FELT_SHA, MESH

        if digest(MESH) != FELT_SHA:
            raise ValueError("Unverified lab background mesh")
        env.update(SENSETWIN_COLLECT_CONTACTS="1", SENSETWIN_OVRTX_CAMERA_SPP="8",
                   SENSETWIN_STUDIO_EXPOSURE_EV="2.5")
    if code == "D06":
        env["D06_PLAN"] = "d06plan.csv"
    args = [int(code[1:]), case]
    # OVRTX uses a shared renderer during stage initialization. Serialize the
    # camera jobs for this bundle even when multiple launchers start at once.
    import fcntl

    with (root / "native/launch.py").open("rb") as renderer:
        fcntl.flock(renderer, fcntl.LOCK_EX)
        if code == "D01":
            invoke(Path(__file__).with_name("native_stack.py"), [case], home, env, output)
        else:
            invoke(home / "launch.py", args, home, env, output)
    if code == "D06":
        # The clearance audit uses the team's dual-arm collision rig.
        shutil.copyfile(source / "single.py", source / "D06/single.py")
        (source / "kit").symlink_to(root / "geometry/kit", target_is_directory=True)
    audit_env = environment(root, [root / "libs", root / "mj340"])
    try:
        if code == "D01":
            from .native_stack import verify_result

            (source / "score.json").write_text(json.dumps(verify_result(source, case), indent=2))
        else:
            invoke(source / "check_group.py", args, source, audit_env, output, "audit.log")
    except (RuntimeError, ValueError):
        # Keep diagnostic traces available if the offline verifier itself fails.
        for folder in [source / code, *source.glob("cups*")]:
            if folder.is_dir():
                shutil.move(str(folder), output / folder.name)
        raise
    score = read(source / "score.json")
    if code == "D02" and score["accepted"]:
        import numpy as np
        from .native_pitcher import PEG_ROLLING_M, swing_metrics

        episode = source / score["paths"][0]
        row = score["results"][0]
        with np.load(episode.with_name(episode.name + "-seat.npz"), allow_pickle=False) as trace:
            row["swing"] = swing_metrics(trace["objects"], row["release_cue"])
        row["peg_rolling_m"] = PEG_ROLLING_M
        (source / "score.json").write_text(json.dumps(score, indent=2))
    for relative in score["paths"]:
        path = source / relative
        if not (path / "pilot.npz").is_file():
            raise ValueError(f"{code} missing RGB-D trajectory")
    for folder in {Path(p).parts[0] for p in score["paths"]}:
        shutil.move(str(source / folder), output / folder)
    shutil.copyfile(source / "score.json", output / "score.json")
    return score["accepted"]


def execute(task, output, *, case=0, root=None, collect=False, arm_pilot=None, pad_pilot=None):
    if pad_pilot is not None and (not collect or task.code != "T05" or case != 0 or pad_pilot != "g1-face"):
        raise ValueError("G1 pad pilot requires collect T05 case 0")
    if arm_pilot is not None and (not collect or PILOTS.get(task.code) != arm_pilot):
        raise ValueError("Only matching arm pilots may be collected")
    if arm_pilot == "panda-pour" and case != 0:
        raise ValueError("A01 arm pilot supports case 0 only")
    if arm_pilot == "piper-peg" and case != 0:
        raise ValueError("A05 PiPER pilot supports case 0 only")
    if arm_pilot == "piper-cell" and case != 0:
        raise ValueError("O05 PiPER pilot supports case 0 only")
    if arm_pilot == "panda-driver" and case != 0:
        raise ValueError("Only audited O01 case 0 is supported")
    if arm_pilot == "panda-press" and case != 0:
        raise ValueError("Only audited A04 case 0 is supported")
    if arm_pilot == "panda-bead" and case != 0:
        raise ValueError("Only audited A02 case 0 is supported")
    if arm_pilot == "panda-can" and case not in (0, 1):
        raise ValueError("Only audited A03 cases 0 and 1 are supported")
    if task != resolve_task(task.task_id):
        raise ValueError("Only the current task definition can run")
    if task.mode == "replay" and (task.code != "O04" or case != 0):
        raise ValueError("Only the selected O04 playback is available")
    if case < 0:
        raise ValueError("Case must be non-negative")
    root = bundle_root(root)
    output = Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Keep experimental output outside the immutable task bundle")
    section = group(task.code)
    verify(root, {section, "geometry", "native"} if arm_pilot == "panda-pour" else
           {section, "geometry"} if task.code == "D06" or arm_pilot in ("panda-can", "panda-bead", "panda-press", "panda-driver") else {section})
    output.mkdir(parents=True, exist_ok=False)
    record = dict(task_id=task.task_id, code=task.code, version=task.version, mode=task.mode,
                  case=case, scope=task.scope, lock_sha256=digest(LOCK))
    if collect and task.code == "D04" and os.getenv("SENSETWIN_D04_GRIP_PILOT") in GRIP_VARIANTS:
        record["controller_pilot"] = os.environ["SENSETWIN_D04_GRIP_PILOT"]
    if pad_pilot:
        script = WORKER.parent / "multimodal/swipe_g1.py"
        home = root / "team/tasks" / task.code / task.version
        env = environment(root, [root / "libs", home])
        env["PYTHONSAFEPATH"] = "1"
        invoke(script, ["simulate", case, output], home, env, output)
        run = output / "r000-touch"
        record.update(pad_pilot=pad_pilot, pad_asset_sha256=digest(output / "pad_asset.json"),
                      metrics_sha256=digest(output / "metrics.json"), scoring_sha256=digest(run / "metrics.json"),
                      trajectory_sha256=digest(run / "trace.npz"))
        passed = read(output / "metrics.json")["passed"]
    elif arm_pilot:
        if task.code == "A05":
            from .multimodal.pipeline import plectrum_asset
            plectrum_asset(root, task)
        if task.code == "O01":
            from .multimodal.pipeline import driver_assets
            driver_assets(root)
        if task.code == "A04":
            from .multimodal.pipeline import mill_assets
            mill_assets(root)
        script = WORKER.parent / "multimodal" / (TOOLS[task.code] + "_arm.py")
        home = root / "team/tasks" / task.code / task.version
        if task.code in ("A02", "A03", "A04", "A05"):
            home = root / "audio/SenseTwin-Audio-Engine-V2" / task.version
        if task.code == "A01":
            home = root / "audio/temp/a500-a01"
        paths = [root / "libs", home]
        if task.code in ("A01", "A02", "A03", "A04"):
            paths.append(root / "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/tasks/D05/render-task")
        if task.code == "O02":
            paths.extend([root / "mj337", home.parent / "dimm-v2"])
        if task.code == "T03":
            paths.append(root / "mj340")
        env = environment(root, paths)
        env["SENSETWIN_TASK_ROOT"] = str(root)
        env["PYTHONSAFEPATH"] = "1"
        invoke(script, ["simulate", case, output], home, env, output)
        info = read(output / "metrics.json")
        if (info["version"], info["case"], info["arm_pilot"], info["worker_sha256"]) != (
                task.version, case, arm_pilot, digest(script)):
            raise ValueError("Mismatched arm dynamics worker receipt")
        record.update(arm_pilot=arm_pilot, metrics_sha256=digest(output / "metrics.json"),
                      trajectory_sha256=digest(output / "arm.npz"))
        if task.code in ("A01", "A02", "A03", "A04", "A05", "O01"):
            record["mic_sha256"] = digest(output / "mic.wav")
        passed = info["passed"]
    elif task.mode == "replay":
        folder = root / "team/tasks/O04" / task.version
        for name in ("O04-V13-B.mp4", "float.glb", "selected.json"):
            shutil.copy2(folder / name, output / name)
        passed = None
    elif section == "team":
        passed = mechanical(task, case, root, output)
        if task.code == "T01" and os.environ.get("SENSETWIN_T01_RUNTIME"):
            record["physics_runtime_sha256"] = digest(output / "runtime.json")
    elif section == "audio":
        passed = audio(task, case, root, output)
    else:
        with tempfile.TemporaryDirectory(prefix="twin26-") as tmp:
            if section == "native":
                passed = native(task, case, root, output, Path(tmp), collect=collect)
            else:
                passed = physics(task, case, root, output, Path(tmp))
    record["passed"] = passed
    (output / "result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record
