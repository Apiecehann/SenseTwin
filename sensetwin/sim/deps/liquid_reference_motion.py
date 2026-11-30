"""Translation-frame coordinates for offline liquid references (tasks §22.1)."""
import numpy as np


def translating_frame(poses, fps):
    """Return origin displacement and effective gravity in metres and m/s².

    Axes never rotate. Both moving and world-fixed boundaries must subtract
    this displacement; rendered liquid and vessels must add it back.
    """
    positions = np.asarray(poses, dtype=np.float64)[:, :3]
    if len(positions) < 3 or not np.isfinite(positions).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('translation frame requires at least three finite poses and positive fps')
    velocity = np.gradient(positions, 1 / fps, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, 1 / fps, axis=0, edge_order=2)
    return positions - positions[0], np.array([0., 0., -9.81]) - acceleration


def receiver_sweep(poses, shift, gravity, task):
    """Bound the receiver in the translating frame once transfer can begin."""
    poses = np.asarray(poses)
    tilted = np.flatnonzero(1 - 2 * (poses[:, 3]**2 + poses[:, 4]**2) < np.cos(np.deg2rad(15)))
    first = int(tilted[0]) if len(tilted) else 0
    acceleration = np.array([0., 0., -9.81]) - gravity
    if first and np.linalg.norm(acceleration[:first], axis=1).max() > 3:
        first = 0
    wet_shift = shift[first:]
    lo = np.array([.39, -.01, -.01]) - wet_shift.max(0)
    hi = np.array([.61, .21, .28 if task == 'fill' else .11]) - wet_shift.min(0)
    return lo, hi, first
