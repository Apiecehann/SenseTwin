"""Scripted, headless, one-way drive collection without online audio."""

import argparse
from contextlib import closing
from pathlib import Path

from . import benchmark_env_class, benchmark_scripted as script
from .audio_intervals import Intervals
from .audio_publication import require
from .benchmark_scoring import outcome
from .physical_archive import record
from .physical_frame import HZ
from .physical_scene import SCRAPE, TUNING


def _run(env, ctx, controller, writer, limit, debug):
    total = round(env.task.duration_s * HZ)
    stop = min(total, limit or total)
    for i in range(stop):
        script.set_context(ctx, i)
        diverged = _advance(env, ctx, controller, writer, debug)
        if any((diverged, i >= getattr(ctx, "episode_end_step", total))):
            break
    return _result(ctx, controller, diverged, total)


def _advance(env, ctx, controller, writer, debug):
    if script.controller_step(controller, ctx):
        return True
    env.advance()
    writer.append()
    if debug:
        print(ctx.step_idx, ctx.time_s, ctx.phase, flush=True)
    return False


def _result(ctx, controller, diverged, total):
    end = min(total - 1, getattr(ctx, "episode_end_step", total))
    if not diverged and ctx.step_idx < end:
        return None
    success, metrics = outcome(ctx.task, ctx, diverged, controller)
    return dict(source="native_bench", success=bool(success), metrics=metrics)


def capture(task, path, *, seed=42, frames=None, debug=False):
    require(frames is None or frames > 0, "expected positive frame count")
    require(not Path(path).exists(), "drive already exists")
    env = benchmark_env_class().from_task_id(
        task, intervals=Intervals(), include_cameras=False,
        tactile_type="none",
    )
    with closing(env):
        env.reset(seed=seed)
        ctx = script.prepare_script(env, headless=True)
        controller = env.task.controller_factory(ctx)
        env.settle(8)
        with record(path, env, ctx) as writer:
            result = _run(env, ctx, controller, writer, frames, debug)
            writer.finish(result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(SCRAPE, TUNING))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--debug", action="store_true")
    print(capture(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
