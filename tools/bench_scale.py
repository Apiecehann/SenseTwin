"""Measurement: how wide can one process's simulation go, and what does a step cost at each width?

The point of native parallel simulation is that the cost of a step should be roughly *flat* in the number of
environments until the GPU saturates: one call steps every world. This tool measures that curve rather than assuming it,
by building the task's scene at each width, stepping it, and reporting the cost per control step, the throughput, and
the device memory in use.

    python tools/bench_scale.py --envs 1,16,64,256,1024 --steps 20
    python tools/bench_scale.py --auto --preset approximate     # double the width until something fails

Two things about the number it prints are deliberate and worth reading before quoting it:

* the controller is ``zero``, so the arm holds a pose and the physics is a settled scene. This is the *scene's* cost, not a
  trajectory's; the comparison between widths is the measurement, and an absolute steps/s figure from here is an upper
  bound rather than a prediction;
* a width that does not fit is reported rather than raised. The largest width that builds *and* steps is the answer to
  "as many as possible", and finding it by doubling costs a few builds instead of a guess.

Every width is built and closed in the same process, one after another — which is also the mechanism the framework
relies on for several tasks in one process: ``env.close()`` releases the process-wide simulation singleton.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from control import build_controller  # noqa: E402
from deps.settings import ConfigFileError  # noqa: E402
from hardware.sensors.views import read_views_config  # noqa: E402
from runtime.cfg import DEFAULT_PHYSICS_PRESET, PHYSICS_PRESETS, InstanceCfg  # noqa: E402
from tasks.config_file import read_task_config  # noqa: E402
from tasks.registry import load_cfg, load_env  # noqa: E402

DEFAULT_TASK = "OSL-MoveCup-Franka-Warp-Play-v0"
"""The deterministic play variant: no reset noise, so two widths differ in width and not in layout."""


@dataclass(slots=True)
class Row:
    """One width's measurement.

    Attributes:
        num_envs: Environments built [-].
        build_s: Wall-clock seconds to build the scene [s].
        step_s: Mean wall-clock seconds per control step [s].
        steps: Control steps measured [-].
        gpu_used_gb: Device memory in use after the build [GiB].
        gpu_peak_gb: Peak device memory over the run [GiB].
        ok: Whether this width ran at all.
        note: Why it did not, or what to watch.

    The two rates below are derived rather than stored, so a row is what was measured and nothing else.
    """

    num_envs: int
    build_s: float = 0.0
    step_s: float = 0.0
    steps: int = 0
    gpu_used_gb: float = 0.0
    gpu_peak_gb: float = 0.0
    ok: bool = False
    note: str = ""

    @property
    def env_steps_per_s(self) -> float:
        """Environment steps per second [-], i.e. the throughput the width actually buys."""
        return self.num_envs / self.step_s if self.step_s > 0 else 0.0

    @property
    def ms_per_env_step(self) -> float:
        """Milliseconds of wall clock per environment step [ms], i.e. the cost of one world for one step."""
        return 1000.0 * self.step_s / self.num_envs if self.num_envs > 0 else float("inf")

    def to_dict(self) -> dict[str, float | int | bool | str]:
        """Returns the row as a JSON-serializable dictionary.

        Returns:
            Field name to value, with the derived rates.
        """
        return {
            "num_envs": self.num_envs,
            "ok": self.ok,
            "build_s": round(self.build_s, 3),
            "step_s": round(self.step_s, 5),
            "steps": self.steps,
            "env_steps_per_s": round(self.env_steps_per_s, 1),
            "ms_per_env_step": round(self.ms_per_env_step, 4),
            "gpu_used_gb": round(self.gpu_used_gb, 2),
            "gpu_peak_gb": round(self.gpu_peak_gb, 2),
            "note": self.note,
        }


def gpu_memory_gb() -> tuple[float, float]:
    """Returns the device memory in use and the peak, in GiB.

    Returns:
        ``(used, peak)`` in GiB, or ``(0.0, 0.0)`` without CUDA.
    """
    if not torch.cuda.is_available():
        return 0.0, 0.0
    gib = 1024.0**3
    free, total = torch.cuda.mem_get_info()
    return (total - free) / gib, torch.cuda.max_memory_allocated() / gib


def measure(
    *,
    task_id: str,
    make_cfg: Any,
    sensor: Any = None,
    num_envs: int,
    physics_preset: str,
    steps: int,
    warmup: int,
    device: str,
    cuda_graph: bool,
    controller_name: str = "zero",
) -> Row:
    """Builds the scene at one width, steps it, and closes it.

    Args:
        task_id: Registered task id to build — the id whose *environment* builds the config, which a file cannot
            replace: what a file states is the config's fields, not the class.
        make_cfg: Builds a fresh task config for this width. A function rather than an instance because
            :meth:`runtime.cfg.InstanceCfg.apply` writes the width into the config it is given, so one instance handed
            to two widths would carry the first one's `num_envs` and `decimation` into the second.
        sensor: The read sensor file, or ``None``. Applied to each width's config, so a measurement can be of a scene
            that carries and observes the views a study's runs do (`hardware.sensors.views`).
        num_envs: Width to build [-].
        physics_preset: Named resolution to run.
        steps: Control steps to measure [-].
        warmup: Control steps to take before measuring, so the first step's compilation is not in the mean [-].
        device: Device to run on.
        cuda_graph: Whether the physics manager captures its step.
        controller_name: Controller to drive it with.

    Returns:
        The row, with ``ok=False`` and a note if the width did not build or step.
    """
    row = Row(num_envs=num_envs)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    instance = InstanceCfg(
        device=device,
        num_envs=int(num_envs),
        physics_preset=physics_preset,
        cuda_graph=bool(cuda_graph),
        seed=7,
    )
    env = None
    try:
        cfg = make_cfg()
        if sensor is not None:
            sensor.apply(cfg)
            cfg.sensors.observation()
        cfg = instance.apply(cfg)
        instance.verify({task_id: cfg.physics_requirement}, context=task_id)
        started = time.perf_counter()
        env = load_env(task_id)(cfg)
        row.build_s = time.perf_counter() - started
        row.gpu_used_gb, _ = gpu_memory_gb()

        controller = build_controller(controller_name)
        controller.reset()
        for _ in range(max(0, int(warmup))):
            env.step(controller.act(env))
        started = time.perf_counter()
        for _ in range(int(steps)):
            env.step(controller.act(env))
        elapsed = time.perf_counter() - started
        row.steps = int(steps)
        row.step_s = elapsed / max(1, int(steps))
        _, row.gpu_peak_gb = gpu_memory_gb()
        row.ok = True
    except (RuntimeError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
        row.note = f"{type(exc).__name__}: {str(exc).splitlines()[0][:180]}"
    finally:
        if env is not None:
            env.close()
    return row


def widths(envs: str, *, auto: bool, start: int, limit: int) -> list[int]:
    """Returns the widths to try, either as listed or by doubling until the limit.

    Args:
        envs: Comma-separated widths.
        auto: Whether to double instead.
        start: First width in auto mode.
        limit: Last width to try in auto mode.

    Returns:
        The widths, ascending.
    """
    if not auto:
        return sorted({int(part) for part in envs.split(",") if part.strip()})
    out = []
    width = max(1, int(start))
    while width <= limit:
        out.append(width)
        width *= 2
    return out


def main(argv: list[str] | None = None) -> int:
    """Runs the measurement.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` if at least one width ran, ``1`` if none did.
    """
    parser = argparse.ArgumentParser(prog="python tools/bench_scale.py", description=__doc__.splitlines()[0])
    # A scene is named one way or the other: a registered id, or a file that names its own id and the settings to
    # change. Mutually exclusive, so one measurement cannot be of two scenes.
    named = parser.add_mutually_exclusive_group()
    named.add_argument("--task", default=DEFAULT_TASK, help=f"registered task id (default: {DEFAULT_TASK})")
    named.add_argument(
        "--task-config",
        default=None,
        metavar="FILE",
        help="YAML file naming the task it configures and the settings to change, e.g. "
        "examples/configs/move-cup.yml (see tasks.config_file). A width curve is a property of a scene, so this is "
        "how the curve of a variant is measured; it resolves to a registered id, which is the *environment* that builds "
        "each width's config, so a file states fields and not a class",
    )
    parser.add_argument(
        "--sensor-config",
        default=None,
        metavar="FILE",
        help="YAML file stating the role of each camera of the measured scene, by name: which are built and observed and "
        "which are recorded only (see hardware.sensors.views); the params themselves are the task config's. An observed "
        "view costs a read per control step, so this is the flag that measures what observing a camera costs at a width",
    )
    parser.add_argument("--envs", default="1,16,64,256,1024", help="comma-separated widths to measure")
    parser.add_argument("--auto", default=False, action=argparse.BooleanOptionalAction, help="double the width until something fails")
    parser.add_argument("--start", type=int, default=16, help="first width in --auto mode")
    parser.add_argument("--limit", type=int, default=32768, help="largest width to try in --auto mode")
    parser.add_argument("--steps", type=int, default=20, help="control steps to measure per width")
    parser.add_argument("--warmup", type=int, default=3, help="control steps to take before measuring")
    parser.add_argument(
        "--preset", default=DEFAULT_PHYSICS_PRESET, choices=sorted(PHYSICS_PRESETS), help="named resolution to measure at"
    )
    parser.add_argument("--device", default="cuda:0", help="device to run on")
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="capture the physics step; on by default because it is what the task ships",
    )
    parser.add_argument("--controller", default="zero", help="controller to drive it with (the cost is the scene's)")
    parser.add_argument("--json", default="", help="write the rows to this JSON file as well")
    args = parser.parse_args(argv)

    # The scene is resolved before a measurement starts, so a file that cannot be read costs a message rather than the
    # first width's build: `read_task_config` and `read_views_config` need no simulator.
    task_id = args.task
    make_cfg: Any = load_cfg(task_id)
    if args.task_config is not None:
        try:
            config_file = read_task_config(args.task_config)
        except ConfigFileError as exc:
            print(f"{exc}", file=sys.stderr)
            return 3
        task_id = config_file.task_id
        make_cfg = config_file.build
        print(f"[bench] config file {config_file.path} -> {task_id}")
    sensor = None
    if args.sensor_config is not None:
        try:
            sensor = read_views_config(args.sensor_config)
        except ConfigFileError as exc:
            print(f"{exc}", file=sys.stderr)
            return 3
        stated = ", ".join(f"{entry.view} {entry.role}" for entry in sensor.block.roles)
        print(f"[bench] sensor file {sensor.path}: {stated or 'the task defines its own sensors, and carries them'}")

    preset = PHYSICS_PRESETS[args.preset]
    print(
        f"[bench] {task_id} at {preset.name} ({preset.physics_hz:g} Hz collision pitch, {preset.solver_us:g} us "
        f"solver step, {preset.num_substeps} sub-steps), controller {args.controller}, "
        f"{args.warmup}+{args.steps} control steps per width"
    )
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        _, total = torch.cuda.mem_get_info()
        print(f"[bench] device {name}, {total / 1024**3:.1f} GiB")

    rows: list[Row] = []
    for width in widths(args.envs, auto=args.auto, start=args.start, limit=args.limit):
        row = measure(
            task_id=task_id,
            make_cfg=make_cfg,
            sensor=sensor,
            num_envs=width,
            physics_preset=args.preset,
            steps=args.steps,
            warmup=args.warmup,
            device=args.device,
            cuda_graph=bool(args.cuda_graph),
            controller_name=args.controller,
        )
        rows.append(row)
        if row.ok:
            print(
                f"[bench] {width:6d} envs  build {row.build_s:6.1f}s  step {1000 * row.step_s:8.2f} ms  "
                f"{row.env_steps_per_s:10.1f} env-steps/s  {row.ms_per_env_step:7.3f} ms/env-step  "
                f"memory {row.gpu_used_gb:5.2f} / peak {row.gpu_peak_gb:5.2f} GiB"
            )
        else:
            print(f"[bench] {width:6d} envs  FAILED  {row.note}")
            if args.auto:
                # The first failure is the answer in auto mode: doubling has bracketed the ceiling.
                break

    ok = [row for row in rows if row.ok]
    if not ok:
        print("[bench] nothing ran; see the failure above", file=sys.stderr)
        return 1
    best = max(ok, key=lambda row: row.env_steps_per_s)
    widest = max(ok, key=lambda row: row.num_envs)
    print(
        f"[bench] widest that ran: {widest.num_envs} envs at {widest.env_steps_per_s:.1f} env-steps/s; "
        f"fastest: {best.num_envs} envs at {best.env_steps_per_s:.1f} env-steps/s"
    )
    if len(ok) > 1:
        cheapest = min(ok, key=lambda row: row.ms_per_env_step)
        print(
            f"[bench] cheapest per env-step: {cheapest.num_envs} envs at {cheapest.ms_per_env_step:.3f} ms "
            f"(the flat part of the curve; above it the GPU is saturated)"
        )
    if args.json:
        Path(args.json).write_text(json.dumps([row.to_dict() for row in rows], indent=2) + "\n", encoding="utf-8")
        print(f"[bench] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
