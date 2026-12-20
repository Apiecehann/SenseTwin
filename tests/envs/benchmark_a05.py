"""Time a prescribed string trajectory and separate Bench prefixes."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from . import a05_interval as fixture


def summary(times):
    return dict(
        first_s=times[0],
        total_s=sum(times),
        warm_p50_s=np.median(times[1:]),
        warm_p95_s=np.percentile(times[1:], 95),
        times_s=times,
    )


def render(payload, digest, count, limit, width):
    start = perf_counter()
    session, nuts, tips = fixture.restore(payload, digest, count)
    restore_s = perf_counter() - start
    times, blocks = [], []
    for offset in range(0, limit, width):
        span = slice(offset, offset + width)
        start = perf_counter()
        block = session.render(offset, nuts[span], tips[span])
        times.append(perf_counter() - start)
        blocks.append(block.pressure_pa)
    pressure = np.vstack(blocks)
    return dict(
        width=width, restore_s=restore_s,
        pressure_sha256=sha256(pressure.tobytes()).hexdigest(),
        **summary(times),
    )


def solve():
    start = perf_counter()
    payload, original, pairs, _ = fixture.prepare()
    prepare_s = perf_counter() - start
    digest = sha256(payload).hexdigest()
    limit = 240000
    runs = [
        render(payload, digest, original.size, limit, width)
        for width in (200, 1600)
    ]
    fixture.require(
        runs[0]["pressure_sha256"] == runs[1]["pressure_sha256"],
        "partition mismatch",
    )
    return dict(
        source=fixture.DIGEST, prescribed=digest,
        samples=limit, prepare_s=prepare_s, strokes=pairs.tolist(),
        runs=runs,
    )


def finalize(receiver, frames):
    start = perf_counter()
    recording = receiver.finish(frames)
    finish_s = perf_counter() - start
    start = perf_counter()
    recording.verify()
    return dict(
        finish_s=finish_s, verify_s=perf_counter() - start,
        model=recording.digest,
        peak_pa=float(np.max(np.abs(recording.pressure))),
    )


def camera_specs(env, observer):
    from sensetwin.envs.sim2real_bench.harness_env import make_sensed_specs

    specs = make_sensed_specs(env, observer is None) or {}
    return {
        key: spec for key, spec in specs.items()
        if spec["modality"] in ("rgb", "depth")
    }


def steps(env, observer, ctx, controller, frames):
    import torch
    from sensetwin.envs.sim2real_bench import benchmark_scripted as script
    from sensetwin.envs.sim2real_bench import strict_audio
    from sensetwin.envs.sim2real_bench.harness_observer import read_preview

    specs = camera_specs(env, observer)
    times, reads = [], []
    torch.cuda.synchronize()
    for index in range(frames):
        start = perf_counter()
        script.set_context(ctx, index)
        failed = script.controller_step(controller, ctx)
        fixture.require(not failed, "controller failed")
        env.advance(render=observer is not None)
        read = perf_counter()
        strict_audio.publish(env, ctx)
        if observer is not None:
            sensed, frames_out = read_preview(env, observer, specs)
            fixture.require(len(sensed) > 0, 'missing camera data')
            fixture.require(len(frames_out) > 0, 'missing frames')
        reads.append(perf_counter() - read)
        env.drain_contact_audio()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return dict(read_s=reads, **summary(times))


def prefix(task, env, observer, mode):
    import torch
    from sensetwin.envs.sim2real_bench import strict_audio
    from sensetwin.envs.sim2real_bench.benchmark_scripted import prepare_script

    start = perf_counter()
    env.reset(seed=42, env_ids=[0])
    ctx = prepare_script(env, observer is None)
    controller = task.controller_factory(ctx)
    env.settle(8, render=observer is not None)
    torch.cuda.synchronize()
    reset_s = perf_counter() - start
    start = perf_counter()
    if mode == "on":
        fixture.require(strict_audio.start(env, ctx, task), "no mic")
    env.enable_contact_audio()
    torch.cuda.synchronize()
    bind_s = perf_counter() - start
    frames = 10
    data = steps(env, observer, ctx, controller, frames)
    if mode == "on":
        data.update(finalize(ctx.strict_receiver, frames))
    return dict(reset_s=reset_s, bind_s=bind_s, **data)


def live(mode):
    from sensetwin.envs.sim2real_bench import strict_audio
    from sensetwin.envs.sim2real_bench.harness_env import build_env
    from sensetwin.envs.sim2real_bench.sim26_tasks_audio import (
        task_aud_05_bimanual_ukulele_tuning,
    )

    from sensetwin.envs.sim2real_bench import strict_recording

    sources = {
        module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (strict_audio, strict_recording)
    }
    fixture.require(mode in ("on", "off", "camera"), "unknown mode")
    task = task_aud_05_bimanual_ukulele_tuning()
    if mode == "on":
        task = strict_audio.configure(task, fixture.empirical.instrument)
    start = perf_counter()
    env, observer = build_env(
        task, 0, mode != "camera", "xense", 640, 480, 4, 4,
        "PathTracing", True,
    )
    build_s = perf_counter() - start
    try:
        run = prefix(task, env, observer, mode)
        return dict(build_s=build_s, sources=sources, **run)
    finally:
        env.close()


def main():
    output = Path(sys.argv[1])
    mode = sys.argv[2]
    output.mkdir(parents=True, exist_ok=True)
    result = solve() if mode == "solve" else live(mode)
    (output / f"{mode}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
