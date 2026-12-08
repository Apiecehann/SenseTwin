"""Hardware safety guards for Franka FR3 / Panda closed-loop control and telemetry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

# Official Franka Research 3 (FR3) joint position limits [rad]
FR3_JOINT_LOWER = np.array(
    [-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159],
    dtype=np.float64,
)
FR3_JOINT_UPPER = np.array(
    [2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159],
    dtype=np.float64,
)

# Official Franka Emika Panda (FER) joint position limits [rad]
PANDA_JOINT_LOWER = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float64,
)
PANDA_JOINT_UPPER = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float64,
)

FRANKA_MODEL_LIMITS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "fr3": (FR3_JOINT_LOWER, FR3_JOINT_UPPER),
    "panda": (PANDA_JOINT_LOWER, PANDA_JOINT_UPPER),
}


class SafetyStopError(RuntimeError):
    """Raised when a physical safety envelope or telemetry freshness invariant fails."""


def franka_joint_bounds(
    robot_model: str = "fr3",
    *,
    margin_rad: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(lower_7d, upper_7d)` for `'fr3'` or `'panda'` shrunk by `margin_rad`."""
    key = robot_model.lower().strip()
    if key not in FRANKA_MODEL_LIMITS:
        raise ValueError(f"Unknown Franka robot_model {robot_model!r}; expected 'fr3' or 'panda'")
    if not np.isfinite(margin_rad) or margin_rad < 0.0 or margin_rad >= 0.2:
        raise ValueError(f"margin_rad must be in [0.0, 0.2); got {margin_rad!r}")
    lo_raw, hi_raw = FRANKA_MODEL_LIMITS[key]
    lo = lo_raw + float(margin_rad)
    hi = hi_raw - float(margin_rad)
    if np.any(lo >= hi):
        raise ValueError(f"margin_rad={margin_rad} collapses joint limits for {robot_model}")
    return lo, hi


def clip_franka_joints(
    q: np.ndarray,
    *,
    robot_model: str = "fr3",
    margin_rad: float = 0.01,
) -> np.ndarray:
    """Clip a 7-DoF Franka joint target inside `robot_model` limits."""
    arr = np.asarray(q, dtype=np.float64).reshape(7)
    if not np.all(np.isfinite(arr)):
        raise SafetyStopError("Non-finite Franka joint command rejected")
    lo, hi = franka_joint_bounds(robot_model, margin_rad=margin_rad)
    return np.clip(arr, lo, hi).astype(np.float32)


def limit_joint_delta(
    current_q: np.ndarray,
    target_q: np.ndarray,
    *,
    max_delta_rad: float = 0.08,
    robot_model: str = "fr3",
    margin_rad: float = 0.01,
) -> tuple[np.ndarray, bool]:
    """Intersect `[current_q - max_delta, current_q + max_delta]` with model limits in a single step.

    Raises `SafetyStopError` if `current_q` lies so far outside the configured `robot_model`
    envelope that no target within `max_delta_rad` satisfies the joint limits (preventing a
    Panda-vs-FR3 limit mismatch from ever commanding a large snap motion).
    """
    if not np.isfinite(max_delta_rad) or max_delta_rad <= 0.0:
        raise ValueError(f"max_delta_rad must be finite positive; got {max_delta_rad!r}")
    cur = np.asarray(current_q, dtype=np.float64).reshape(7)
    tgt = np.asarray(target_q, dtype=np.float64).reshape(7)
    if not (np.all(np.isfinite(cur)) and np.all(np.isfinite(tgt))):
        raise SafetyStopError("Non-finite joint state or target encountered")

    model_lo, model_hi = franka_joint_bounds(robot_model, margin_rad=margin_rad)
    allowed_lo = np.maximum(cur - float(max_delta_rad), model_lo)
    allowed_hi = np.minimum(cur + float(max_delta_rad), model_hi)
    if np.any(allowed_lo > allowed_hi + 1e-12):
        bad = np.nonzero(allowed_lo > allowed_hi + 1e-12)[0].tolist()
        raise SafetyStopError(
            f"Measured joint(s) {bad} ({cur[bad].round(4).tolist()} rad) lie outside "
            f"{robot_model!r} envelope by more than max_delta_rad={max_delta_rad}; refusing snap move"
        )
    bounded = np.clip(tgt, allowed_lo, allowed_hi)
    clamped = bool(np.any(np.abs(bounded - tgt) > 1e-9))
    return bounded.astype(np.float32), clamped


def check_tracking_error(
    measured_q: np.ndarray,
    reference_q: np.ndarray | None,
    *,
    max_tracking_error_rad: float = 0.15,
) -> float:
    """Raise `SafetyStopError` if measured joint lag exceeds `max_tracking_error_rad`."""
    if not np.isfinite(max_tracking_error_rad) or max_tracking_error_rad <= 0.0:
        raise ValueError(f"max_tracking_error_rad must be finite positive; got {max_tracking_error_rad!r}")
    if reference_q is None:
        return 0.0
    cur = np.asarray(measured_q, dtype=np.float64).reshape(7)
    ref = np.asarray(reference_q, dtype=np.float64).reshape(7)
    if not (np.all(np.isfinite(cur)) and np.all(np.isfinite(ref))):
        raise SafetyStopError("Non-finite joint state in tracking error check")
    err = float(np.max(np.abs(cur - ref)))
    if not (err <= float(max_tracking_error_rad)):
        raise SafetyStopError(
            f"Joint tracking error {err:.4f} rad exceeds limit {max_tracking_error_rad:.4f} rad"
        )
    return err


def clamp_cartesian_delta(
    current_pos_m: np.ndarray,
    delta_pos_m: np.ndarray,
    delta_rotvec_rad: np.ndarray,
    *,
    workspace_low_m: tuple[float, float, float] = (0.20, -0.45, 0.02),
    workspace_high_m: tuple[float, float, float] = (0.78, 0.45, 0.68),
    max_step_pos_m: float = 0.03,
    max_step_rot_rad: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bound a single-step Cartesian EEF delta anchored directly to live `current_pos_m`.

    Because the step is anchored to `current_pos_m` (never open-loop accumulated across blocked
    contacts), a zero input (`delta_pos_m = 0`) inside the workspace ALWAYS yields zero motion.
    Returns `(target_pos_m, bounded_delta_pos_m, bounded_delta_rotvec_rad)`.
    """
    if not (np.isfinite(max_step_pos_m) and max_step_pos_m > 0.0):
        raise ValueError(f"max_step_pos_m must be finite positive; got {max_step_pos_m!r}")
    if not (np.isfinite(max_step_rot_rad) and max_step_rot_rad > 0.0):
        raise ValueError(f"max_step_rot_rad must be finite positive; got {max_step_rot_rad!r}")

    cur = np.asarray(current_pos_m, dtype=np.float64).reshape(3)
    dpos = np.asarray(delta_pos_m, dtype=np.float64).reshape(3)
    drot = np.asarray(delta_rotvec_rad, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(cur)) and np.all(np.isfinite(dpos)) and np.all(np.isfinite(drot))):
        raise SafetyStopError("Non-finite Cartesian pose or delta rejected")

    lo = np.asarray(workspace_low_m, dtype=np.float64).reshape(3)
    hi = np.asarray(workspace_high_m, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(lo >= hi):
        raise ValueError(f"Invalid Cartesian workspace bounds: low={lo.tolist()}, high={hi.tolist()}")

    dpos_step = np.clip(dpos, -float(max_step_pos_m), float(max_step_pos_m))
    rot_norm = float(np.linalg.norm(drot))
    if rot_norm > float(max_step_rot_rad) and rot_norm > 1e-9:
        drot_step = drot * (float(max_step_rot_rad) / rot_norm)
    else:
        drot_step = drot

    target_pos = np.clip(cur + dpos_step, lo, hi)
    effective_delta = np.clip(target_pos - cur, -float(max_step_pos_m), float(max_step_pos_m))
    return (
        target_pos.astype(np.float32),
        effective_delta.astype(np.float32),
        drot_step.astype(np.float32),
    )


@dataclass(slots=True)
class SourceFreshnessTracker:
    """Detects both dead connections AND frozen FCI streams without refreshing on duplicate polls."""

    stale_after_s: float = 0.25
    require_source_clock: bool = True
    _last_packet_token: Any = None
    _last_source_time_s: float | None = None
    _last_advance_mono_s: float | None = None
    _last_receive_mono_s: float | None = None
    packets_seen: int = 0
    advances_seen: int = 0

    def __post_init__(self) -> None:
        if not np.isfinite(self.stale_after_s) or self.stale_after_s <= 0.0:
            raise ValueError(f"stale_after_s must be finite positive; got {self.stale_after_s!r}")

    def observe(
        self,
        source_time_s: float | None,
        now_mono_s: float,
        *,
        packet_token: Any = None,
    ) -> bool:
        """Record a packet arrival. Duplicate `packet_token` polls do NOT refresh arrival time."""
        if not np.isfinite(now_mono_s):
            raise ValueError("now_mono_s must be finite")
        if packet_token is not None and packet_token == self._last_packet_token:
            return False
        self._last_packet_token = packet_token
        self._last_receive_mono_s = float(now_mono_s)
        self.packets_seen += 1
        if source_time_s is not None and np.isfinite(source_time_s) and float(source_time_s) > 0.0:
            src = float(source_time_s)
            if self._last_source_time_s is None:
                self._last_source_time_s = src
                self._last_advance_mono_s = float(now_mono_s)
            elif src > self._last_source_time_s + 1e-9:
                self._last_source_time_s = src
                self._last_advance_mono_s = float(now_mono_s)
                self.advances_seen += 1
        return True

    def is_fresh(self, now_mono_s: float) -> tuple[bool, str]:
        if not np.isfinite(now_mono_s):
            return False, "invalid monotonic clock"
        if self._last_receive_mono_s is None:
            return False, "no telemetry packets received"
        recv_age = float(now_mono_s) - self._last_receive_mono_s
        if not (recv_age <= self.stale_after_s):
            return False, f"no new packet received for {recv_age:.3f}s (> {self.stale_after_s:.3f}s)"
        if self.require_source_clock and self._last_source_time_s is None:
            return False, "telemetry packet lacks a valid hardware source timestamp"
        if self._last_advance_mono_s is not None:
            adv_age = float(now_mono_s) - self._last_advance_mono_s
            if not (adv_age <= self.stale_after_s) and self.packets_seen >= 2:
                return (
                    False,
                    f"source timestamp frozen for {adv_age:.3f}s (check Franka Desk FCI mode)",
                )
        return True, "ok"

    def require_fresh(self, now_mono_s: float) -> None:
        ok, reason = self.is_fresh(now_mono_s)
        if not ok:
            raise SafetyStopError(f"Stale robot state stream: {reason}")
