"""Damped modal bank and its complex radiation."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.constants import LOG_RT60_AMPLITUDE_RATIO, PI
from .listener import RadiationSource


@dataclass(frozen=True)
class ModalBank:
    """One body's damped modes and their native complex radiation gain.

    ``radiation_gain`` is the one-metre pressure per unit modal velocity as a
    complex value: its real part drives the velocity channel and its imaginary
    part the acceleration/omega channel. The rendered modal pressure is
    ``Re(g) * v + Im(g) * a / omega``; a real gain is the legacy
    velocity-only readout.

    A bank with no mode is an answer, not a placeholder: every mode the body
    computed is silent — outside the audio band, a zero-frequency motion, or
    reduced away by its constraints — so the rendered pressure is exactly
    zero. A graph nobody built cannot produce one: the spec requires an
    element, and every element states its coordinates.
    """

    frequency_hz: np.ndarray
    rt60_s: np.ndarray
    mass_kg: np.ndarray
    radiation_gain: np.ndarray    # complex Pa/(m/s) at 1 m
    per_event_pickup_gains: np.ndarray
    labels: tuple[str, ...]
    loss_eta: np.ndarray
    # (kx, ky) in rad/m, aligned with the sorted modes.
    plate_wavenumbers: np.ndarray | None = None
    # True when this body's radiating surface bounds a sealed air volume.
    encloses_air: bool = False
    # True when each event drive is the mass-normalized amplitude of every
    # mode at that event's contact point. Such a bank answers a force at the
    # point with the body's own receptance, so a contact need not re-derive
    # which part of the body flexes.
    mass_normalized_drives: bool = False
    # Optional live projector; excluded from value equality and representation.
    radiation_source: RadiationSource | None = field(
        default=None, compare=False, repr=False)
    # Far-field radiation resistance per mass-normalized mode, in N s/m.
    # Legacy banks may omit it; object-level energy accounting requires it.
    radiation_resistance: np.ndarray | None = None

    def __post_init__(self):
        f = np.asarray(self.frequency_hz, dtype=float)
        rt = np.asarray(self.rt60_s, dtype=float)
        m = np.asarray(self.mass_kg, dtype=float)
        g = np.asarray(self.radiation_gain, dtype=complex)
        eta = np.asarray(self.loss_eta, dtype=float)
        resistance = self.radiation_resistance
        if resistance is not None:
            resistance = np.asarray(resistance, dtype=float)
        p = np.asarray(self.per_event_pickup_gains, dtype=float)
        n = len(f)
        shapes = (rt.shape, m.shape, g.shape, eta.shape)
        if resistance is not None:
            shapes += (resistance.shape,)
        if f.ndim != 1 or any(shape != (n,) for shape in shapes):
            raise ValueError(
                "ModalBank 1D arrays must share identical mode count"
            )
        if p.ndim != 2 or p.shape[1] != n:
            raise ValueError(
                "ModalBank per_event_pickup_gains must have shape "
                "(n_events, n_modes)"
            )
        if len(self.labels) != n:
            raise ValueError(
                "ModalBank labels length must match mode count"
            )
        if (self.plate_wavenumbers is not None
                and np.shape(self.plate_wavenumbers) != (n, 2)):
            raise ValueError(
                "Plate wavevectors must align with the modal bank"
            )
        if n > 0:
            if not (np.all(np.isfinite(f)) and np.all(f > 0)):
                raise ValueError(
                    "ModalBank frequencies must be finite and positive"
                )
            if not (np.all(np.isfinite(rt)) and np.all(rt > 0)):
                raise ValueError(
                    "ModalBank rt60_s must be finite and positive"
                )
            if not (np.all(np.isfinite(m)) and np.all(m > 0)):
                raise ValueError(
                    "ModalBank mass_kg must be finite and positive"
                )
            if not (np.all(np.isfinite(g))):
                raise ValueError(
                    "ModalBank radiation_gain must be finite"
                )
            if not (np.all(np.isfinite(eta)) and np.all(eta > 0)):
                raise ValueError(
                    "ModalBank loss_eta must be finite and positive"
                )
        if not np.all(np.isfinite(p)):
            raise ValueError(
                "ModalBank per_event_pickup_gains must be finite"
            )
        if resistance is not None:
            if not np.all(np.isfinite(resistance)) or np.any(resistance < 0):
                raise ValueError(
                    "ModalBank radiation_resistance must be finite and "
                    "non-negative"
                )
            object.__setattr__(self, "radiation_resistance", resistance)
        # Keep the native complex contract even when a caller passes a real
        # gain array (a purely resistive or legacy source).
        object.__setattr__(self, "radiation_gain", g)

    @property
    def gain_rad(self) -> np.ndarray:
        """Real (velocity-channel) radiation component, for legacy readers."""
        return np.asarray(self.radiation_gain, dtype=complex).real

    @property
    def quadrature_gain(self) -> np.ndarray:
        """Imaginary (acceleration/omega) radiation component."""
        return np.asarray(self.radiation_gain, dtype=complex).imag

    @property
    def radiation_magnitude(self) -> np.ndarray:
        """Magnitude of the complex radiation gain (never negative)."""
        return np.abs(np.asarray(self.radiation_gain, dtype=complex))

    @property
    def bending_modes(self) -> np.ndarray:
        """The modes whose surface carries a bending wavenumber.

        A bending mode varies across its surface in both directions. A rigid
        body motion states the pair zero, and a bank that states no surface at
        all has no bending mode to report.
        """
        if self.plate_wavenumbers is None:
            return np.zeros(len(self.frequency_hz), dtype=bool)
        return np.all(np.asarray(self.plate_wavenumbers) > 0.0, axis=1)

    def with_radiation_scale(self, scale: float) -> "ModalBank":
        """Scale the complex radiation gain and its live projector together."""
        source = self.radiation_source
        return replace(
            self,
            radiation_gain=np.asarray(
                self.radiation_gain, dtype=complex
            ) * scale,
            radiation_resistance=(
                None if self.radiation_resistance is None
                else np.asarray(self.radiation_resistance) * scale ** 2),
            radiation_source=(source.with_scale(scale)
                              if source is not None else None),
        )

    def with_damping_load(self, load: float) -> "ModalBank":
        """Add a parallel damping load and re-derive RT60 and loss factor."""
        rate = (LOG_RT60_AMPLITUDE_RATIO / self.rt60_s
                + load / (2 * self.mass_kg))
        rt60 = LOG_RT60_AMPLITUDE_RATIO / rate
        eta = (LOG_RT60_AMPLITUDE_RATIO
               / (PI * self.frequency_hz * rt60)
               if len(self.frequency_hz) else self.loss_eta)
        return replace(self, rt60_s=rt60, loss_eta=eta)
