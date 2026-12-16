"""One independent interpreter per expert. Upstream modules use unqualified imports."""

from __future__ import annotations

import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np


def select(items, index):
    try:
        return next(islice(items, index, index + 1))
    except StopIteration:
        raise ValueError(f"Case {index} is outside the source design") from None


def observe_chip(b, key, job, event, out):
    """Tap the original physics loop. Preserve the optical pickup guard and branch untouched."""
    import platform
    from unittest.mock import patch

    sys.path.insert(0, str(Path(__file__).resolve().parent / "multimodal"))
    from swipe import pad_contacts

    initial, contacts = [], []
    advance, read = b.Trial.tick, b.Trial.read_force
    count = 0

    def tick(trial, *args, **kwargs):
        if not initial:
            if trial.nsub != 12 or b.FREQ != 120 or trial.d.time != 0:
                raise ValueError("Unexpected T01 integration clock")
            initial.append(trial.d.qpos.copy())
        return advance(trial, *args, **kwargs)

    def sample(trial):
        nonlocal count
        forces = read(trial)
        count += 1
        if count % 48 == 0:
            ids = {g: int(a) for g, a in enumerate(trial.gids) if a in (0, 1)}
            contacts.extend(pad_contacts(trial.m, trial.d, ids, count // 48))
        return forces

    with patch.object(b.Trial, "tick", tick), patch.object(b.Trial, "read_force", sample):
        trial = b.prefix(key, job).branch(event, "touch", None).finish()
    if count != 12 * len(trial.qpos) or not initial or not contacts:
        raise ValueError("Incomplete T01 observation")
    metrics = b.save(trial, out)
    np.savez_compressed(
        out / "chip.npz", qpos=trial.qpos, ctrl=trial.commands, poses=trial.poses,
        q0=initial[0], contacts=[p for p in contacts if p[0] < len(trial.qpos)//4],
        platform=platform.system(), numpy=np.__version__, mujoco=b.mj.__version__,
        prefix=trial.prefix, prefix_sha=metrics["prefix_sha"], pickup=key,
    )
    return metrics


def tactile(code, i, out):
    if code == "T01":
        import run_batch as b

        key, job = select(b.scenes(), i // 4)
        event = select(b.events(job), i % 4)
        return observe_chip(b, key, job, event, out)
    if code == "T02":
        import batch14 as b

        if (b.mj.__version__, b.np.__version__) != ("3.12.0", "1.26.4"):
            raise ValueError("T02 contact-v14 requires MuJoCo 3.12.0 and NumPy 1.26.4 for repeatable contact")
        scene = select(b.scenes(), i)
        record, arrays = b.record(b.Trial(scene).execute14("normal"))
        np.savez_compressed(out / "trajectory.npz", **arrays)
        (out / "contact.json").write_text(json.dumps(record, allow_nan=False))
        return record["row"]
    if code == "T03":
        import batch6 as b

        scene, surface, level, _ = b.jobs6(out)[i]
        probe = b.prepare(scene, surface, level, "one")
        choice = b.decision(b.cue(scene, level), probe.events[0])[0]
        sim = (b.tilted(scene, surface, level) if b.path_id("full", choice) == "angled"
               else b.prepare(scene, surface, level, choice))
        assert probe.events[0] == sim.events[0]
        arrays, _ = b.regulated(sim, "event")
        result = b.score6(scene, surface, level, "event", "full", sim.begin,
                          sim.events, arrays, sorted(sim.bad))
        np.savez_compressed(out / "trajectory.npz", **arrays)
        return result["row"]
    if code == "T04":
        import batch13 as b

        job = select(b.schedule(), i)
        (out / "states").mkdir()
        b.solve(job, out)
        with np.load(out / b.name(job, "touch")) as data:
            return json.loads(str(data["result"]))
    if code == "T05":
        import batch as b

        return b.call((select(b.design("regular"), i), "touch", out))
    if code == "T06":
        import policy

        result, _, _ = policy.run(select(policy.configs(), i), "touch", out)
        return result
    if code == "T07":
        import batch as b

        scene = select(b.designs(), i)
        info, data = b.run(scene, "touch")
        np.savez_compressed(out / "trajectory.npz", **data)
        return {**info, **b.score(data["state"], scene["desk_mm"], info["camera_mm"])}
    if code == "T08":
        import collect as b

        design = json.loads(Path("design.json").read_text())
        item = select((d for d in design if d["split"] == "train"), i)
        b.run(item["case"], out, **item["options"])
        result = b.assess(item, out)
        return {**result, "passed": result["strict"]}
    raise ValueError(code)


def omni(code, i, out):
    if code == "O01":
        import collect as b
        import sensors

        if i >= b.TRAIN:
            raise ValueError("Outside O01 training design")
        # V2 imports the V1 camera with its own source directory.
        sensors.ROOT = b.V1
        signature = b.signature()
        b.ROOT = out
        b.signature = lambda: signature
        (out / "demos").mkdir()
        (out / "inputs").mkdir()
        return b.collect(i)
    if code == "O02":
        import collect as b

        if i >= b.TRAIN:
            raise ValueError("Outside O02 training design")
        (out / "demos").mkdir()
        b.ROOT = out
        return b.demo(i)
    if code == "O03":
        import collect as b

        # These are the published calibration layouts, never blind evaluation.
        index = select(b.SPLITS["cal"], i)
        (out / "data").mkdir()
        b.ROOT = out
        b.collect(index)
        result = json.loads((out / "data" / f"{index}.json").read_text())
        if len(result["rows"]) != 4:
            raise ValueError("O03 requires the complete decision tree")
        return {"branches": result["rows"], "passed": None}
    if code == "O05":
        import batch as b

        scene, action, row, _ = select(b.schedule("train"), i)
        (out / "data").mkdir()
        b.P = out
        record = b.run_full(scene, action, row, save_extra=True)
        np.savez_compressed(out / "trajectory.npz", **record)
        return {"first": record["first"], "retry": record["next"],
                "passed": bool(record["next"][0])}
    raise ValueError(code)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The physical checks require assertions")
    code, index, destination = sys.argv[1:]
    out = Path(destination)
    run = tactile if code.startswith("T") else omni
    metrics = run(code, int(index), out)
    (out / "metrics.json").write_text(json.dumps(metrics, allow_nan=False, default=lambda x: x.tolist()))
