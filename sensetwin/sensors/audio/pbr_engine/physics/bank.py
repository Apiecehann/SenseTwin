"""Bank for the layer2 physics package."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, replace

from ..core.constants import LOG_RT60_AMPLITUDE_RATIO, PI


@dataclass(frozen=True)
class ModalBank:
    frequency_hz: np.ndarray
    rt60_s: np.ndarray
    mass_kg: np.ndarray
    gain_rad: np.ndarray          # Pa/(m/s), at 1 m
    per_event_pickup_gains: np.ndarray  # generalized force / applied contact force
    labels: tuple[str, ...]
    loss_eta: np.ndarray
    quadrature_gain: np.ndarray | None = None
    plate_wavenumbers: np.ndarray | None = None  # (kx, ky) in rad/m, aligned with the sorted modes

    def __post_init__(self):
        f = np.asarray(self.frequency_hz, dtype=float)
        rt = np.asarray(self.rt60_s, dtype=float)
        m = np.asarray(self.mass_kg, dtype=float)
        g = np.asarray(self.gain_rad, dtype=float)
        eta = np.asarray(self.loss_eta, dtype=float)
        p = np.asarray(self.per_event_pickup_gains, dtype=float)
        n = len(f)
        if f.ndim != 1 or rt.shape != (n,) or m.shape != (n,) or g.shape != (n,) or eta.shape != (n,):
            raise ValueError("ModalBank 1D arrays must share identical mode count")
        if p.ndim != 2 or p.shape[1] != n:
            raise ValueError("ModalBank per_event_pickup_gains must have shape (n_events, n_modes)")
        if len(self.labels) != n:
            raise ValueError("ModalBank labels length must match mode count")
        if self.plate_wavenumbers is not None and np.shape(self.plate_wavenumbers) != (n, 2):
            raise ValueError("Plate wavevectors must align with the modal bank")
        if n > 0:
            if not (np.all(np.isfinite(f)) and np.all(f > 0)):
                raise ValueError("ModalBank frequencies must be finite and positive")
            if not (np.all(np.isfinite(rt)) and np.all(rt > 0)):
                raise ValueError("ModalBank rt60_s must be finite and positive")
            if not (np.all(np.isfinite(m)) and np.all(m > 0)):
                raise ValueError("ModalBank mass_kg must be finite and positive")
            if not (np.all(np.isfinite(g)) and np.all(g >= 0)):
                raise ValueError("ModalBank gain_rad must be finite and non-negative")
            if not (np.all(np.isfinite(eta)) and np.all(eta > 0)):
                raise ValueError("ModalBank loss_eta must be finite and positive")
        if not np.all(np.isfinite(p)):
            raise ValueError("ModalBank per_event_pickup_gains must be finite")
        if self.quadrature_gain is not None:
            q = np.asarray(self.quadrature_gain, dtype=float)
            if q.shape != (n,) or not np.all(np.isfinite(q)):
                raise ValueError("ModalBank quadrature_gain must be finite and match mode count")

    def with_damping_load(self, load: float) -> "ModalBank":
        """Add a parallel damping load and re-derive RT60 and loss factor."""
        rate = (LOG_RT60_AMPLITUDE_RATIO / self.rt60_s
                + load / (2 * self.mass_kg))
        rt60 = LOG_RT60_AMPLITUDE_RATIO / rate
        eta = (LOG_RT60_AMPLITUDE_RATIO / (PI * self.frequency_hz * rt60)
               if len(self.frequency_hz) else self.loss_eta)
        return replace(self, rt60_s=rt60, loss_eta=eta)
