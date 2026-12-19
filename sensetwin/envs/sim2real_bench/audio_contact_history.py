"""Causal short history for canonical Bench contact approach speeds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

APPROACH_WINDOW_S = 0.25


@dataclass(frozen=True)
class _BodyState:
    time_s: float
    poses: np.ndarray
    twists: np.ndarray


@dataclass
class _PairState:
    active: bool = False
    last_positive_s: float = float("-inf")


class ApproachHistory:
    """Remember pre-step motion and separate approach from sustained load."""

    def __init__(self) -> None:
        self._states: dict[int, list[_BodyState]] = {}
        self._pairs: dict[tuple[int, str], _PairState] = {}

    def reset(self, world: int) -> None:
        self._states.pop(world, None)
        self._pairs = {
            key: value for key, value in self._pairs.items()
            if key[0] != world
        }

    def record(self, world: int, time_s: float,
               poses: np.ndarray, twists: np.ndarray) -> None:
        """Append one causal state per world and sampling timestamp."""
        if not np.isfinite(time_s):
            return
        states = self._states.setdefault(world, [])
        if states and time_s <= states[-1].time_s:
            return
        states.append(_BodyState(
            float(time_s), poses.copy(), twists.copy(),
        ))
        cutoff = float(time_s) - APPROACH_WINDOW_S
        states[:] = [state for state in states if state.time_s >= cutoff]

    def pair_onset(self, world: int, name: str, positive: bool) -> bool:
        """Return whether this sample starts a new approach episode."""
        pair = self._pairs.get((world, name))
        return bool(positive and (pair is None or not pair.active))

    def observe_pair(self, world: int, name: str, time_s: float,
                     positive: bool) -> None:
        """Update load continuity after approach motion is evaluated."""
        if not np.isfinite(time_s):
            return
        key = (world, name)
        pair = self._pairs.setdefault(key, _PairState())
        pair.active = bool(positive)
        if positive:
            pair.last_positive_s = float(time_s)

    def peak_closing(self, world: int, name: str, time_s: float,
                     point_a: np.ndarray, point_b: np.ndarray,
                     normal: np.ndarray, body_a: int, body_b: int,
                     com: np.ndarray) -> float:
        """Find positive closing after the previous positive contact."""
        pair = self._pairs.get((world, name))
        after = pair.last_positive_s if pair else float("-inf")
        states = _approach_states(self._states.get(world, ()), time_s, after)
        closings = (
            _state_closing(
                state, point_a, point_b, normal, body_a, body_b, com,
            )
            for state in states
        )
        return max(
            (closing for closing in closings if closing is not None),
            default=0.0,
        )


def _approach_states(states, time_s, after):
    return (
        state for state in states
        if _in_approach_window(state.time_s, time_s, after)
    )


def _in_approach_window(state_s: float, time_s: float, after: float) -> bool:
    cutoff = float(time_s) - APPROACH_WINDOW_S
    return state_s <= time_s and state_s >= cutoff and state_s > after


def _state_closing(state, point_a, point_b, normal, body_a, body_b, com):
    first = point_velocity(body_a, point_a, state.poses, state.twists, com)
    second = point_velocity(body_b, point_b, state.poses, state.twists, com)
    if first is None or second is None:
        return None
    closing = float(np.dot(first - second, normal))
    return closing if np.isfinite(closing) else None


def contact_motion(geometry, poses, twists, com):
    normal, point_a, point_b, load, body_a, body_b = geometry
    first = point_velocity(body_a, point_a, poses, twists, com)
    second = point_velocity(body_b, point_b, poses, twists, com)
    if first is None or second is None:
        return None
    relative = first - second
    closing = float(np.dot(relative, normal))
    slip = relative - closing * normal
    values = np.asarray((load, closing, *slip))
    if not np.isfinite(values).all():
        return None
    return closing, float(np.linalg.norm(slip))


def point_velocity(body, point, poses, twists, com):
    twist = twists[body]
    if not np.isfinite(twist).all() or not np.isfinite(com[body]).all():
        return None
    quaternion = unit(poses[body, 3:7])
    if quaternion is None or not np.isfinite(poses[body, :3]).all():
        return None
    center = poses[body, :3] + rotate(quaternion, com[body])
    return twist[:3] + _cross(twist[3:], point - center)


def unit(vector: np.ndarray) -> np.ndarray | None:
    vector = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 1e-12:
        return None
    return vector / length


def rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    xyz, w = quaternion[:3], float(quaternion[3])
    product = _cross(xyz, vector)
    return vector + 2.0 * (w * product + _cross(xyz, product))


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cross two individual vectors without NumPy's axis handling."""
    x, y, z = first
    u, v, w = second
    return np.array((y * w - z * v, z * u - x * w, x * v - y * u))
