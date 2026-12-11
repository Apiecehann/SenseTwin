"""Preview buffers and report construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class PreviewState:
    """Mutable buffers for one scripted preview."""

    def __init__(
        self,
        *,
        writer: Any | None,
        total_steps: int,
        tactile_type: str,
    ) -> None:
        self.writer = writer
        self.ready_frames = None
        self.total_steps = int(total_steps)
        self.tactile_type = tactile_type
        self.times: list[float] = []
        self.forces: list[float] = []
        self.speeds: list[float] = []
        self.activities: list[float] = []
        self.fills: list[float] = []
        self.tactile_forces: list[float] = []
        self.indents: list[float] = []
        self.areas: list[float] = []
        self.best_tactile: dict[str, Any] | None = None
        self.best_score = -1.0
        self.pointcloud_count = 0
        self.impulses: list[tuple[float, float, str]] = []

    def append_driver(
        self,
        ctx: Any,
        *,
        pair: float,
        speed: float,
        active: float,
    ) -> None:
        """Appends one control-step contact driver sample."""
        self.times.append(float(ctx.time_s))
        self.forces.append(
            pair if active > 0.0 or speed > 0.015 else 0.0
        )
        self.speeds.append(speed if speed > 0.012 else 0.0)
        self.activities.append(active)
        self.fills.append(float(ctx.fill_fraction))

    def finish(
        self,
        output: Path,
        task: Any,
        custom_events: list[tuple[float, float, str]],
    ) -> None:
        """Writes contact and tactile artifacts for the preview."""
        times = np.asarray(self.times, dtype=np.float64)
        forces = np.asarray(self.forces, dtype=np.float64)
        speeds = np.asarray(self.speeds, dtype=np.float64)
        impulses = list(custom_events)
        impulses.extend(_impulses(times, forces, speeds))
        impulses.sort(key=lambda item: item[0])
        self.impulses = impulses
        np.savez(
            output / "contact_driver.npz",
            times=times,
            force_n=forces,
            speed_m_s=speeds,
            activity=np.asarray(self.activities, dtype=np.float64),
            fill_fraction=np.asarray(self.fills, dtype=np.float64),
            impulse_times=np.asarray(
                [item[0] for item in impulses],
                dtype=np.float64,
            ),
            impulse_energy_j=np.asarray(
                [item[1] for item in impulses],
                dtype=np.float64,
            ),
            duration_s=np.asarray([self.total_steps / 30.0], dtype=np.float64),
        )
        if self.best_tactile is not None:
            self._write_tactile(output)

    def _write_tactile(self, output: Path) -> None:
        assert self.best_tactile is not None
        snapshot = self.best_tactile
        payload: dict[str, Any] = dict(
            tactile_type=np.asarray([self.tactile_type]),
            force_n=np.asarray(self.tactile_forces, dtype=np.float32),
            peak_indent_mm=np.asarray(self.indents, dtype=np.float32),
            contact_area_mm2=np.asarray(self.areas, dtype=np.float32),
            left_rgb=snapshot["left"].diagnostics.native_rgb,
            left_indent_mm=(
                snapshot["left"].diagnostics.native_depth_m * 1000.0
            ),
            right_rgb=snapshot["right"].diagnostics.native_rgb,
            right_indent_mm=(
                snapshot["right"].diagnostics.native_depth_m * 1000.0
            ),
        )
        for name, pad in snapshot["pads"].items():
            payload[f"{name}_rgb"] = pad.diagnostics.native_rgb
            payload[f"{name}_indent_mm"] = (
                pad.diagnostics.native_depth_m * 1000.0
            )
        np.savez_compressed(output / "tactile_stream.npz", **payload)


def _impulses(
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
) -> list[tuple[float, float, str]]:
    events = []
    delta = np.diff(forces, prepend=0.0)
    last = -1.0
    for index in range(4, len(delta)):
        event = _impact_event(
            delta[index],
            speeds[index],
            forces[index - 1],
            times[index],
            last,
        )
        if event is None:
            continue
        events.append(event)
        last = float(times[index])
    return events


def _impact_event(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> tuple[float, float, str] | None:
    if not _is_impact(force_delta, speed, previous_force, time_s, last_time):
        return None
    energy = min(
        0.08,
        max(0.002, 0.0018 * force_delta * (0.15 + speed)),
    )
    return float(time_s), float(energy), "contact_impact"


def _is_impact(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> bool:
    if force_delta <= 2.0:
        return False
    if speed <= 0.025 and previous_force >= 0.25:
        return False
    return time_s - last_time >= 0.12


def report(
    task: Any,
    result: dict[str, Any],
    *,
    tactile_type: str,
) -> dict[str, Any]:
    """Builds the unchanged preview report."""
    state: PreviewState = result["state"]
    forces = np.asarray(state.forces, dtype=np.float64)
    return {
        "task_id": task.task_id,
        "modality": task.modality,
        "robot_mode": task.robot_mode,
        "tactile_hardware": _hardware(task, tactile_type),
        "tactile_type": _tactile_type(task, tactile_type),
        "title_en": task.title_en,
        "title_zh": task.title_zh,
        "success": result["success"],
        "metrics": result["metrics"],
        "duration_s": state.total_steps / 30.0,
        "frames": _frames(state),
        "peak_force_n": float(forces.max(initial=0.0)),
        "impulse_count": len(state.impulses),
        "pointcloud_3d_pts": state.pointcloud_count,
        "tactile_peak_indent_mm": round(
            max(state.indents, default=0.0),
            3,
        ),
        "tactile_peak_area_mm2": round(
            max(state.areas, default=0.0),
            1,
        ),
        "audio_meta": _audio_metadata(task),
    }


def _has_tactile(task: Any, tactile_type: str = "xense") -> bool:
    return (
        str(tactile_type).lower().strip() != "none"
        and task.modality in ("tactile", "omni")
    )


def _hardware(task: Any, tactile_type: str) -> str:
    kind = str(tactile_type).lower().strip()
    if not _has_tactile(task, kind):
        return "Stock"
    return (
        "OpenViTac XenseWS"
        if kind == "xense"
        else "GelSight Mini"
    )


def _tactile_type(task: Any, tactile_type: str) -> str:
    kind = str(tactile_type).lower().strip()
    if _has_tactile(task, kind):
        return kind
    return "none"


def _frames(state: PreviewState) -> int:
    if state.writer is None:
        return state.total_steps
    return int(state.writer.frames)


def _audio_metadata(task: Any) -> dict[str, Any]:
    audio = task.audio_meta
    cavity = audio.cavity_pitch_hz
    return {
        "material": audio.material,
        "mechanism": audio.mechanism,
        "prompt": audio.prompt,
        "mass_kg": audio.mass_kg,
        "damping_scale": audio.damping_scale,
        "texture_cutoff_hz": audio.texture_cutoff_hz,
        "shaker_preset": audio.shaker_preset,
        "cavity_pitch_hz": _cavity_values(cavity),
    }


def _cavity_values(
    cavity: tuple[float, float] | None,
) -> list[float] | None:
    if cavity is None:
        return None
    return list(cavity)
