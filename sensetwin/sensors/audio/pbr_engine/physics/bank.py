"""Damped modal bank and its complex radiation."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.constants import LOG_RT60_AMPLITUDE_RATIO, PI
from .listener import RadiationSource


def _aligned(count, values):
    if any(np.shape(row) != (count,) for row in values):
        raise ValueError("ModalBank 1D arrays must share identical mode count")


def _positive(value, name):
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array) & (array > 0)):
        raise ValueError(f"ModalBank {name} must be finite and positive")


def _resistance(value, count):
    array = np.asarray(value, dtype=float)
    _aligned(count, (array,))
    if not np.all(np.isfinite(array) & (array >= 0)):
        raise ValueError(
            "ModalBank radiation_resistance must be finite and non-negative")
    return array


def _pickups(value, count):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != count:
        raise ValueError(
            "ModalBank per_event_pickup_gains must have shape "
            "(n_events, n_modes)")
    if not np.all(np.isfinite(array)):
        raise ValueError("ModalBank per_event_pickup_gains must be finite")


def _metadata(labels, waves, count):
    if len(labels) != count:
        raise ValueError("ModalBank labels length must match mode count")
    if waves is not None and np.shape(waves) != (count, 2):
        raise ValueError("Plate wavevectors must align with the modal bank")


@dataclass(frozen=True)
class ModalBank:
    """One body's damped modes and their native complex radiation gain.

    ``radiation_gain`` is the one-metre pressure per unit modal velocity as a
    complex value: its real part drives the velocity channel and its imaginary
    part the acceleration/omega channel. The rendered modal pressure is
    ``Re(g) * v + Im(g) * a / omega``; a real gain is the legacy
    velocity-only readout.

    The assembled bank includes every positive frequency of the reduced
    system. Free motion remains in the structural reference. A graph with
    no oscillatory modes gives an empty bank.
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
        n = f.size
        gain = np.asarray(self.radiation_gain, dtype=complex)
        _aligned(n, (f, self.rt60_s, self.mass_kg, gain, self.loss_eta))
        _pickups(self.per_event_pickup_gains, n)
        _metadata(self.labels, self.plate_wavenumbers, n)
        _positive(f, "frequencies")
        _positive(self.rt60_s, "rt60_s")
        _positive(self.mass_kg, "mass_kg")
        _positive(self.loss_eta, "loss_eta")
        if not np.all(np.isfinite(gain)):
            raise ValueError("ModalBank radiation_gain must be finite")
        if self.radiation_resistance is not None:
            resistance = _resistance(self.radiation_resistance, n)
            object.__setattr__(self, "radiation_resistance", resistance)
        object.__setattr__(self, "radiation_gain", gain)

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
