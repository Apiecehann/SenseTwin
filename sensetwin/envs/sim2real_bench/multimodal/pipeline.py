"""Single-case, interruptible pilot collection, isolated from training datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from .cabinet import GRIP_VARIANTS
from .visual_assets import SUBJECTS, visual_asset
from .arm_pilots import PILOTS, TOOLS, protocol
from ..current import (
    LOCK,
    NATIVE,
    bundle_root,
    copy_inputs,
    digest,
    environment,
    execute,
    group,
    invoke,
    read,
    verify,
)

HERE = Path(__file__).resolve().parent
FIXTURE_SCRIPTS = {
    "A03": "tins.py",
    "O02": "dimm.py",
    "O05": "mouse.py",
    "T02": "fixture_replay.py",
    "T03": "fixture_replay.py",
}
KINEMATIC = {"A02": "beads", "A04": "grinder", "A05": "ukulele"}
REPLAY_TRACES = (
    set(FIXTURE_SCRIPTS) | set(KINEMATIC) | {"A01", "O01", "T01", "T04", "T05", "T06", "T07", "T08"}
)
# Describe limitations of each current expert, independently of its task score.
GAPS = {
    "O03": "Calibration only. Branch scores cannot qualify an episode.",
    "O04": "Approved playback only. No collection or training.",
}


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def validate_record(task, record, case):
    fields = dict(
        code=task.code,
        task_id=task.task_id,
        version=task.version,
        case=case,
        mode=task.mode,
        lock_sha256=digest(LOCK),
    )
    if any(record.get(k) != v for k, v in fields.items()) or "passed" not in record:
        raise ValueError("Expert record has different task/version/case/source")
    if (task.code in ("O03", "O04")) != (record["passed"] is None):
        raise ValueError("Unexpected verdict or restriction")
    return fields


def inventory(raw):
    """Index unconverted inputs without inventing missing observations."""
    import numpy as np

    items = {}
    for path in sorted(raw.rglob("*")):
        if not path.is_file() or path.suffix not in (
            ".json",
            ".log",
            ".wav",
            ".npy",
            ".npz",
            ".mp4",
            ".glb",
            ".ready",
        ):
            continue
        item = dict(bytes=path.stat().st_size, sha256=digest(path))
        if path.suffix == ".npz":
            # Read headers only. Object arrays in a third-party trace must never be unpickled.
            import zipfile

            arrays = {}
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if not name.endswith(".npy"):
                        continue
                    with archive.open(name) as f:
                        fmt = np.lib.format
                        version = fmt.read_magic(f)
                        header = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}.get(
                            version
                        )
                        if header:
                            shape, _, dtype = header(f)
                            arrays[name[:-4]] = dict(shape=list(shape), dtype=str(dtype))
            item["arrays"] = arrays
        if path.suffix == ".npy":
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            item.update(shape=list(x.shape), dtype=str(x.dtype))
        items[path.relative_to(raw).as_posix()] = item
    return items


def instructions(code, folder):
    if code == "D01":
        return "Stack blocks bottom to top: " + read(folder / "result.json")["row"]["target"]
    return {
        "O01": "Seat the screw and withdraw the tool after the clutch signal",
        "A01": "Meter liquid by sound and stop delivery at the target volume",
        "A02": "Dose the requested number of steel beads into the cup",
        "A03": "Shake the three tins and sort each one into the corresponding dock",
        "A04": "Release the coffee grinder button at the target grind",
        "A05": "Tune the ukulele to 440 Hz and verify the pitch after release",
        "O02": "Insert the memory module and engage the latches",
        "O05": "Press and reseat the mouse battery",
        "T08": "Unscrew the bottle cap",
        "T01": "Transfer the fragile chip between dishes without slipping or crushing it",
        "T02": "Align and insert the power adapter",
        "T03": "Wipe the tilted whiteboard",
        "T04": "Screw the amber light bulb into the socket",
        "T05": "Swipe the card through the reader",
        "T06": "Unzip the pencil case, retreating when blocked",
        "T07": "Lift and place the lid of the damped box",
        "D02": "Hang the pitcher on its peg",
        "D03": "Insert the target book in the " + ("lower" if "lower" in folder.name else "upper") + " shelf",
        "D04": "Put the green cube on the " + folder.name.split("-")[-1] + " side of the cabinet",
        "D05": "Insert the single white rose into the vase",
        "D06": "Cap the black marker",
        "D07": "Fold both temples and place the glasses in the case",
        "D08": "Hang the frame on both hooks",
    }[code]


def bottle_aux(source):
    return [source.with_name(source.stem + s) for s in ("_grip.npy", "_drive.npy", ".json")]


def episodes(raw, code, case):
    if code in PILOTS and (raw / "arm.npz").is_file():
        if read(raw / "result.json").get("arm_pilot") != PILOTS[code] or any(
            (raw / name).exists()
            for name in (
                "demos",
                "trajectory.npz",
                "fixture.npz",
                "A01",
                "A02",
                "A03",
                "A04",
                "A05",
                "ukulele.npz",
                "trial.npz",
                "current.npz",
            )
        ):
            raise ValueError("Ambiguous arm source")
        yield f"case{case:03d}", raw, raw / "arm.npz"
    elif code in REPLAY_TRACES:
        if code == "T08":
            sources = [p for p in raw.rglob("*.npy") if p.with_name(p.stem + "_drive.npy").exists()]
        else:
            sources = list(
                raw.rglob(
                    {
                        "O05": "trajectory.npz",
                        "A01": "trace.npz",
                        "A02": "trial.npz",
                        "A03": "trial.npz",
                        "A05": "trial.npz",
                        "A04": "current.npz",
                        "O01": "demos/*.npz",
                        "O02": "demos/*.npz",
                        "T02": "trajectory.npz",
                        "T03": "trajectory.npz",
                        "T01": "chip.npz",
                        "T04": "*-touch.npz",
                        "T05": "trace.npz",
                        "T06": "*-touch.npz",
                        "T07": "trajectory.npz",
                    }[code]
                )
            )
        if len(sources) != 1:
            raise ValueError("Missing or ambiguous state trace")
        yield f"case{case:03d}", raw, sources[0]
    elif code in NATIVE:
        score = read(raw / "score.json")
        paths = score["paths"]
        if (
            score["task"] != code
            or score["slot"] != case
            or score["accepted"] is not True
            or len(set(paths)) != len(paths)
            or len(paths) != (2 if code in ("D03", "D04") else 1)
            or len(paths) != len(score["results"])
            or any(r["accepted"] is not True for r in score["results"])
        ):
            raise ValueError("Incomplete current group")
        if code == "D01":
            from ..native_stack import fixed_row

            row = score["results"][0]["row"]
            if row != fixed_row(row):
                raise ValueError("D01 order or layout mismatch")
        for rel in paths:
            folder = (raw / rel).resolve()
            if not folder.is_relative_to(raw):
                raise ValueError("Path outside raw evidence")
            if code == "D01" and read(folder / "result.json")["row"] != row:
                raise ValueError("D01 score and episode disagree")
            yield folder.name, folder, None
    else:
        states = raw / "states"
        ready = read(states / f"{case:03d}.ready")
        key = ready["key"]
        if Path(key).name != key:
            raise ValueError("Invalid episode key")
        score = read(states / (key + "-score.json"))
        if score["accepted"] is not True or ready["seed"] != score["seed"]:
            raise ValueError("Invalid expert acceptance or seed")
        yield key, states, states / (key + ".npz")


def audio_trial_inputs(source):
    return [source.with_suffix(".json"), source.with_name("mic.wav"), source.with_name("done.json")]


def mill_inputs(source):
    return [
        source.with_name(name)
        for name in ("previous.npz", "previous-full.wav", "current-full.wav", "episode.json", "done.json")
    ]


def driver_assets(root):
    name = "team/tasks/O01/driver-v1/GO2.glb"
    if digest(root / name) != read(LOCK.with_name("visuals.lock.json"))[name][1]:
        raise ValueError("Unverified GO2 mesh")
    return [panda_asset(root), root / name, root / "team/tasks/D05/render-task/arm.py"]


def mill_assets(root):
    name = "audio/Twin26-Team-20261213/tasks/A04/mill-v2/models/empty.glb"
    asset = root / name
    if digest(asset) != read(LOCK.with_name("visuals.lock.json"))[name][1]:
        raise ValueError("Unverified mill-v2 geometry")
    return [panda_asset(root), asset]


def panda_asset(root):
    robot = "geometry/kit/review3d/D05/rose355/fullarm/A.xml"
    if digest(root / robot) != read(LOCK)[robot][-1]:
        raise ValueError("Unverified Panda model")
    return root / robot


def plectrum_asset(root, task):
    name = f"audio/SenseTwin-Audio-Engine-V2/{task.version}/plectrum.py"
    asset = root / name
    if digest(asset) != read(LOCK.with_name("visuals.lock.json"))[name][1]:
        raise ValueError("Unverified plectrum geometry")
    return asset


def tuning_inputs(root, source, task):
    return [
        source.with_suffix(".json"),
        source.with_suffix(".wav"),
        source.with_name("done.json"),
        plectrum_asset(root, task),
    ]


def replay(root, raw, task, case, source):
    code = task.code
    tactile = code in REPLAY_TRACES
    rose = code == "D05"
    out = raw / (
        "bulb.npz" if code == "T04" else "swipe.npz" if code == "T05" else "rose.npz" if rose else "piper.npz"
    )
    marker = out.with_suffix(".source.json")
    script = HERE / (
        "swipe.py"
        if code in ("T04", "T05")
        else "tactile_replay.py" if tactile else "rose.py" if rose else "piper.py"
    )
    if code == "A01":
        script = HERE / "jet.py"
        out = raw / "jet.npz"
        marker = out.with_suffix(".source.json")
    if code == "O01":
        script = HERE / "tool_replay.py"
        out = raw / "tool.npz"
        marker = out.with_suffix(".source.json")
    if code in KINEMATIC:
        script = HERE / (KINEMATIC[code] + ".py")
        out = raw / (KINEMATIC[code] + ".npz")
        marker = out.with_suffix(".source.json")
    pad_trial = code == "T05" and (raw / "pad_asset.json").is_file()
    if pad_trial:
        script = HERE / "swipe_g1.py"
    arm_trial = code in PILOTS and source.name == "arm.npz"
    if arm_trial:
        script = HERE / (TOOLS[code] + "_arm.py")
        out = raw / "arm_render.npz"
        marker = out.with_suffix(".source.json")
    elif code in FIXTURE_SCRIPTS:
        script = HERE / FIXTURE_SCRIPTS[code]
        out = raw / "fixture.npz"
        marker = out.with_suffix(".source.json")
    if code == "T01":
        script = HERE / "chip.py"
        out = raw / "chip_render.npz"
        marker = out.with_suffix(".source.json")
    from .studio import MESH, FELT_SHA

    if digest(MESH) != FELT_SHA:
        raise ValueError("Unexpected studio mesh")
    deps = [source, script, HERE / "rose.py", HERE / "lab.py", HERE / "rig.py", HERE / "studio.py", MESH]
    if code in SUBJECTS:
        asset = visual_asset(root, code)
        deps.extend([asset, HERE / "subjects.py", HERE / "subjects.vert", HERE / "subjects.frag"])
        if rose:
            deps.append(panda_asset(root))
    if code in ("T01", "T04", "T05"):
        deps.append(HERE / "fr3_camera.py")
    if code == "A01":
        if arm_trial:
            deps.extend([HERE / "jet.py", raw / "mic.wav", raw / "metrics.json", raw / "trial.json", raw / "trace.npz",
                         root / "native/d02_review/pitcher/d02_mug.usdc", root / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"])
        else:
            deps.extend(source.with_name(k) for k in ("mic.wav", "trial.json", "done.json"))
    elif code == "O01":
        if arm_trial:
            deps.extend([*driver_assets(root), raw / "mic.wav"])
        deps.extend([raw / "metrics.json", root / "team/tasks/O01/fm/fixture.npz"])
    elif arm_trial and code in ("A02", "A03", "A04"):
        if code == "A04":
            deps.append(mill_assets(root)[1])
        if code == "A02":
            deps.append(HERE / "beads.py")
        deps.extend(
            [
                raw / "metrics.json",
                raw / "mic.wav",
                root / "geometry/kit/review3d/D05/rose355/fullarm/A.xml",
                root
                / "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/tasks/D05/render-task/arm.py",
            ]
        )
    elif code in ("A02", "A03"):
        deps.extend(audio_trial_inputs(source))
        if code == "A02":
            deps.append(panda_asset(root))
    elif code == "A04":
        deps.extend(mill_inputs(source))
        deps.extend(mill_assets(root))
    elif arm_trial and code == "A05":
        deps.extend([plectrum_asset(root, task), HERE / "ukulele.py", raw / "mic.wav", raw / "metrics.json"])
    elif code == "A05":
        deps.extend(tuning_inputs(root, source, task))
    elif code == "T01":
        deps.append(source.with_name("metrics.json"))
    elif code == "T05":
        deps.append(source.with_name("pad.npz"))
        if pad_trial:
            deps.extend([HERE / "swipe.py", raw / "pad_asset.json", raw / "metrics.json"])
    elif arm_trial and code == "O05":
        deps.extend(
            [HERE / "tactile_replay.py", HERE / "piper.py", HERE / "aligned.py", raw / "metrics.json"]
        )
    elif arm_trial:
        deps.extend(
            [
                HERE / "fr3_camera.py",
                HERE / "aligned.py",
                root / "team/tasks/arm-t01-t05/fr3.xml",
                raw / "metrics.json",
            ]
        )
    elif code in FIXTURE_SCRIPTS:
        deps.append(HERE / "aligned.py")
        if code == "O02":
            deps.append(HERE / "fixture_replay.py")
    elif not rose and code != "T04":
        deps.extend((HERE / "piper.py", HERE / "aligned.py"))
    if code == "T08":
        deps.extend(bottle_aux(source))
    if code == "O05" and not arm_trial:
        deps.extend(raw.glob("data/*-extra.npz"))
    if not tactile:
        deps.append(source.with_suffix(".json"))
    provenance = {p.name: digest(p) for p in deps}
    if code == "O01" and not arm_trial:
        provenance["inputs/" + source.name] = digest(raw / "inputs" / source.name)
    if code == "D08":
        aux = source.with_name(source.stem + "-contacts.npz")
        provenance[aux.name] = digest(aux)
    if out.exists():
        # Only the D-series capture loops changed. Older T/A/O replays used
        # the exact same imported camera and contact helpers. Match known file
        # revisions explicitly, keeping the remainder of the receipt strict.
        receipt = read(marker) if marker.is_file() else {}
        if task.track != "geometric":
            compatible = {
                "rose.py": (
                    "5b1f324b0a1cd97202c689c498ccefe38e8015e2032848d8afc81f455b8e716b",
                    "f7494914403a04846497a84cd8fe64ebdcfd9849cf39ce41d2269d5a068aa13b",
                    "a0d58f914a9e038c4ac43b2effdb4b0bc45cb2f56163b7500650c836d9f7d986",
                ),
                "piper.py": (
                    "34b0bb93274b4f3eb00535011cad52fc9cda9fbfd20a40fd78c950cc0d72ee6d",
                    "d1d553f2c1c728357f1ffaceff5007fe0dcd5ac5464cea10349b4f6246536a19",
                    "09bfca7ba5a3ba2c327e9e30b2290aeb63f9d1c2fb83e8b22aa2b7db9a273423",
                ),
            }
            for name, (current, *older) in compatible.items():
                archived = receipt.get("inputs", {}).get(name)
                if provenance.get(name) == current and archived in older:
                    provenance[name] = archived
        if receipt != dict(inputs=provenance, output=digest(out)):
            raise ValueError("Unverified or stale replay. Use a new pilot directory.")
        return out
    env = environment(root, [root / "libs", root / ("mj340" if rose else "mj337")])
    env["MUJOCO_GL"] = "egl"
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        stage = Path(tmp)
        if code == "A01":
            paths = [root / "audio/temp/a500-a01", root / "libs"]
            if arm_trial:
                paths.append(root / "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/tasks/D05/render-task")
            env = environment(root, paths)
            env.update(MUJOCO_GL="egl", SENSETWIN_TASK_ROOT=str(root))
            inputs = ["render", case] if arm_trial else []
        elif code in KINEMATIC or code == "A03":
            paths = [root / "libs", root / "audio/SenseTwin-Audio-Engine-V2" / task.version]
            inputs = []
            if code in ("A03", "A04"):
                paths.append(
                    root
                    / "audio/Twin26-Team-20261213/baseline/Twin26-20261215-r1/files/tasks/D05/render-task"
                )
            if code == "A02" and not arm_trial:
                inputs = [panda_asset(root)]
            if code == "A04":
                inputs = mill_assets(root)
            env = environment(root, paths)
            env.update(MUJOCO_GL="egl", TWIN26_AUDIT_CACHE=str(stage / "audit"))
            if arm_trial:
                inputs = ["render", case]
                env["SENSETWIN_TASK_ROOT"] = str(root)
        elif tactile:
            cwd = root / "team/tasks" / code / task.version
            paths = [root / "libs", cwd]
            if code == "O02":
                paths.extend([root / "mj337", cwd.parent / "dimm-v2"])
            if code == "T03":
                paths.append(root / "mj340")
            env = environment(root, paths)
            env["MUJOCO_GL"] = "egl"
            inputs = [case] if code in ("T01", "O05", "O02", "O01") else [code, case]
            if arm_trial:
                inputs = ["render", case]
                env["SENSETWIN_TASK_ROOT"] = str(root)
        elif rose:
            inputs = [root / "geometry/kit/review3d/D05/rose355/fullarm/A.xml"]
        else:
            kit = copy_inputs("geometry", root, stage) / "kit"
            (kit / "tasks/D06").symlink_to(
                kit / "baseline/Twin26-20261215-r1/files/tasks/D06", target_is_directory=True
            )
            inputs = [kit, code]
        if code in SUBJECTS:
            inputs.append(asset)
        invoke(script, [*inputs, source, stage / out.name], stage, env, raw, "replay-" + uuid4().hex + ".log")
        (stage / out.name).replace(out)
    publish(marker, dict(inputs=provenance, output=digest(out)))
    return out


def pack(task, record, root, base, raw, key, folder, source):
    from .archive import read_native, read_replay, readback, write_shard
    from .preview import render_preview

    code = task.code
    h5 = base / "shards" / f"{code}-{key}.h5"
    h5.parent.mkdir(parents=True, exist_ok=True)
    receipt = h5.with_suffix(".json")
    if source is None:
        trace = folder / "camera_stream.npz"
        inputs = [folder / "pilot.npz", trace if trace.is_file() else folder / "contact_stream.npz"]
        # Only an existing archival D01 shard can have the experimental 240 Hz evidence.
        if code == "D01" and receipt.is_file() and "stack.npz" in read(receipt)["source"]["evidence"]:
            inputs.extend([folder / "stack.npz", folder / "poses.npy"])
    else:
        extra = replay(root, raw, task, record["case"], source)
        inputs = [source, extra] if code in REPLAY_TRACES else [source, source.with_suffix(".json"), extra]
        if code in SUBJECTS:
            inputs.append(extra.with_suffix(".source.json"))
        if record.get("arm_pilot"):
            protocol(code, record["arm_pilot"]).check_evidence(raw, record)
            inputs.extend([raw / "metrics.json", extra.with_suffix(".source.json")])
        if code == "O01" and not record.get("arm_pilot"):
            inputs.extend(
                [raw / "inputs" / source.name, raw / "metrics.json", extra.with_suffix(".source.json")]
            )
        if code == "A01" and record.get("arm_pilot"):
            inputs.extend([raw / "mic.wav", raw / "trial.json", raw / "trace.npz"])
        elif code == "A01":
            inputs.extend(source.with_name(k) for k in ("mic.wav", "trial.json", "done.json"))
            inputs.append(extra.with_suffix(".source.json"))
        if record.get("arm_pilot") and code in ("A02", "A03", "A04", "A05", "O01"):
            inputs.append(raw / "mic.wav")
        elif code in ("A02", "A03"):
            inputs.extend([*audio_trial_inputs(source), extra.with_suffix(".source.json")])
        if code == "A04" and not record.get("arm_pilot"):
            inputs.extend([*mill_inputs(source), extra.with_suffix(".source.json")])
        if code == "A05" and not record.get("arm_pilot"):
            inputs.extend(
                [
                    source.with_suffix(".json"),
                    source.with_suffix(".wav"),
                    source.with_name("done.json"),
                    extra.with_suffix(".source.json"),
                ]
            )
        if code == "T01":
            inputs.append(source.with_name("metrics.json"))
            runtime = source.with_name("runtime.json")
            if runtime.is_file() or "physics_runtime_sha256" in record:
                from .chip_runtime import check_evidence

                if record.get("physics_runtime_sha256") != digest(runtime):
                    raise ValueError("T01 runtime receipt changed")
                check_evidence(source.parent, record["case"])
                inputs.append(runtime)
        if code == "T05":
            inputs.append(source.with_name("pad.npz"))
            if record.get("pad_pilot"):
                from .swipe_data import evidence as check_pad_asset

                check_pad_asset(raw, record)
                inputs.extend(
                    [
                        raw / "pad_asset.json",
                        raw / "metrics.json",
                        extra.with_suffix(".source.json"),
                        source.with_name("result.json"),
                    ]
                )
        if code == "T08":
            inputs.extend(bottle_aux(source))
        if code == "O05" and not record.get("arm_pilot"):
            inputs.extend(raw.glob("data/*-extra.npz"))
    evidence = {(p.relative_to(raw).as_posix() if code == "O01" else p.name): digest(p) for p in inputs}
    expected = dict(code=code, episode=key, evidence=evidence, case=record["case"])
    if h5.exists():
        if not receipt.exists() or read(receipt)["sha256"] != digest(h5):
            raise ValueError("Unverified or modified HDF5. Preserve it and choose a fresh directory.")
        status = readback(h5, expected=expected)
    else:
        with tempfile.TemporaryDirectory(dir=h5.parent) as tmp:
            path = Path(tmp) / h5.name
            if record.get("arm_pilot"):
                data = protocol(code, record["arm_pilot"]).read_arm(source, extra, evidence)
            elif code == "A01":
                from .jet_data import read_jet

                data = read_jet(source, extra, evidence)
            elif code == "O01":
                from .tool_data import read_tool

                data = read_tool(source, extra, evidence)
            elif code == "A02":
                from .bead_data import read_beads

                data = read_beads(source, extra, evidence)
            elif code == "A04":
                from .mill_data import read_mill

                data = read_mill(source, extra, evidence)
            elif code == "A05":
                from .kinematic import read_tuning

                data = read_tuning(source, extra, evidence)
            elif code in FIXTURE_SCRIPTS:
                from .fixture_data import read_fixture

                data = read_fixture(source, extra, code)
                if code == "A03":
                    data["hashes"] = evidence
            else:
                data = (
                    read_native(folder, code == "D06", geometry_only=True)
                    if source is None else read_replay(source, extra, code)
                )
            if record.get("pad_pilot"):
                from .swipe_data import attach

                attach(data, raw, record, source, evidence)
            write_shard(path, task, record, data, episode=key, instruction=instructions(code, folder))
            del data
            status = readback(path, expected=expected)
            publish(receipt, status)
            path.replace(h5)
    status["preview"] = render_preview(h5, status, base / "previews")
    publish(receipt, status)
    return status


def collect(
    task, base, *, case=0, root=None, resume=False, inspect_only=False, arm_pilot=None, pad_pilot=None
):
    """Inspect-only never runs experts. O04 can only be inventoried as approved playback."""
    if pad_pilot is not None and (task.code != "T05" or case != 0 or pad_pilot != "g1-face"):
        raise ValueError("G1 pad pilot requires T05 case 0")
    if arm_pilot is not None and PILOTS.get(task.code) != arm_pilot:
        raise ValueError("Unexpected arm pilot or task")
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
    if arm_pilot == "fr3-wipe" and case != 0:
        raise ValueError("Only the audited T03 rapid case 0 is supported")
    if arm_pilot == "fr3-pdu" and case != 0:
        raise ValueError("Only the audited T02 development case 0 is supported")
    if case < 0 or (task.mode != "simulate" and not inspect_only):
        raise ValueError("Only current simulation pilots may be collected")
    root = bundle_root(root)
    base = Path(base).resolve()
    if base.is_relative_to(root):
        raise ValueError("Pilot output cannot be inside the locked bundle")
    code = task.code
    pilot = os.environ.get("SENSETWIN_D04_GRIP_PILOT")
    if pilot and (code != "D04" or pilot not in GRIP_VARIANTS):
        raise ValueError("Unexpected grip pilot or task")
    key = code if case == 0 else f"{code}-{case}"
    # One writer per pilot case. Kernel release on worker exit permits a safe restart.
    import fcntl

    lock = base / ".locks" / key
    lock.parent.mkdir(exist_ok=True, parents=True)
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _attempt(task, base, key, case, root, resume, inspect_only, arm_pilot, pad_pilot)


def _attempt(task, base, key, case, root, resume, inspect_only, arm_pilot, pad_pilot):
    code = task.code
    raw = base / "raw" / key
    progress = base / "progress" / (key + ".json")
    if not (resume or inspect_only) and (raw.exists() or progress.exists()):
        raise FileExistsError(f"{key} already attempted. Use --resume or a fresh directory.")
    if progress.is_file():
        previous = read(progress)
        if task.track == "geometric" and not inspect_only and any(
            e.get("loadable") and e.get("modality_requirement") != "geometry_only"
            for e in previous.get("episodes", {}).values()
        ):
            raise ValueError("Archived D-series multimodal pilot. Use a fresh directory for camera-only capture.")
        if previous.get("version") != task.version or previous.get("task_id") != task.task_id:
            raise ValueError("Preserve the other task version in a separate pilot directory")
        if previous.get("expert", {}).get("arm_pilot", previous.get("arm_pilot")) != arm_pilot:
            raise ValueError("Keep the fixture and arm pilot in separate directories")
        if (
            previous.get("pad_pilot") != pad_pilot
            or previous.get("expert", {}).get("pad_pilot", pad_pilot) != pad_pilot
        ):
            raise ValueError("Keep T05 pad assets in separate directories")
        history = base / "history" / key
        publish(history / (uuid4().hex + ".json"), previous)
        # Reusing a result requires the exact raw evidence seen at its last completed inspection.
        for name, item in previous.get("inventory", {}).items():
            path = (raw / name).resolve()
            if not path.is_relative_to(raw) or not path.is_file() or digest(path) != item["sha256"]:
                raise ValueError(f"Raw evidence changed: {name}. Use a fresh directory.")
    if task.track != "geometric":
        os.environ.setdefault("SENSETWIN_OPTICS_ROOT", str(root.parent / "optics"))
    state = dict(
        code=code,
        case=case,
        version=task.version,
        task_id=task.task_id,
        mode=task.mode,
        scope=task.scope,
        raw="raw/" + key,
        episodes={},
        training_admitted=False,
    )

    if pad_pilot:
        state["pad_pilot"] = pad_pilot
    if arm_pilot:
        state["arm_pilot"] = arm_pilot

    def save(stage, **fields):
        state.update(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **fields)
        publish(progress, state)
        return state

    try:
        save("checking")
        groups = {group(code)}
        if arm_pilot == "panda-pour":
            groups.update(("geometry", "native"))
        if code == "D06" or arm_pilot in ("panda-can", "panda-bead", "panda-press", "panda-driver"):
            groups.add("geometry")
        verify(root, groups)
        if code in SUBJECTS:
            visual_asset(root, code)
        if not raw.exists():
            if inspect_only:
                return save("missing_raw")
            save("running_expert")
            execute(
                task,
                raw,
                root=root,
                case=case,
                collect=True,
                **({"arm_pilot": arm_pilot} if arm_pilot else {}),
                **({"pad_pilot": pad_pilot} if pad_pilot else {}),
            )
        if not (raw / "result.json").is_file():
            path = raw / "expert.log"
            excerpt = path.read_text(encoding="utf8", errors="replace")[-1400:] if path.is_file() else ""
            return save("expert_incomplete", error=excerpt or "No result.json", inventory=inventory(raw))
        record = read(raw / "result.json")
        validate_record(task, record, case)
        if record.get("pad_pilot") != pad_pilot or bool(pad_pilot) != (raw / "pad_asset.json").exists():
            raise ValueError("Unexpected T05 pad pilot identity")
        if record.get("arm_pilot") != arm_pilot:
            raise ValueError("Unexpected arm pilot identity")
        if record.get("controller_pilot") != os.environ.get("SENSETWIN_D04_GRIP_PILOT"):
            raise ValueError("Use a separate directory for the grip pilot")
        save("expert_done", expert=record)
        if code in GAPS or record["passed"] is not True:
            verdict = {"O03": "calibration_only", "O04": "replay_only"}.get(
                code, "expert_failed" if record["passed"] is False else "raw_only"
            )
            return save(verdict, inventory=inventory(raw), gap=GAPS.get(code, "Expert rejected the episode"))
        for name, folder, source in episodes(raw, code, case):
            save("packing", current=name)
            try:
                state["episodes"][name] = pack(task, record, root, base, raw, name, folder, source)
            except Exception as exc:
                state["episodes"][name] = dict(loadable=False, error=f"{type(exc).__name__}: {exc}")
            save("checked_episode")
        ok = all(e["loadable"] for e in state["episodes"].values()) and bool(state["episodes"])
        stage = "fixture_readback" if code in FIXTURE_SCRIPTS and not arm_pilot else "pilot_readback"
        if code == "A01" and not arm_pilot:
            stage = "process_readback"
            state["gap"] = (
                "Physical fluid trace and audio controller only. No robot, optical pads or wrist camera."
            )
        if code == "O01" and not arm_pilot:
            stage = "tool_readback"
            state["gap"] = (
                "Local tool mechanics and axial force. No full arm, optical pads or physical wrist mount."
            )
        if code == "A02" and not arm_pilot:
            state["gap"] = (
                "Prescribed bottle drive with rigid grasp and offline IK. Only bead/container forces are solved."
            )
        if code == "A03" and not arm_pilot:
            state["gap"] = (
                "Local jaw proxy dynamics, offline arm trajectory used for camera pose. No full-arm actuation."
            )
        if code in KINEMATIC and not arm_pilot:
            stage = "kinematic_readback"
        if code == "A04" and not arm_pilot:
            state["gap"] = (
                "Prescribed button displacement, offline IK and total button load only. No pad contact or full-arm dynamics."
            )
        if code == "A05" and not arm_pilot:
            state["gap"] = (
                "Prescribed pick and tuning-gripper commands, offline IK and solved right pads only. No left pad forces or full-arm dynamics."
            )
        return save(stage if ok else "incomplete", current=None, inventory=inventory(raw))
    except Exception as exc:
        return save("error", error=f"{type(exc).__name__}: {exc}")
