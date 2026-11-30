"""Causal sub-grid bubble excitation, not resolved bubble tracking (docs/04-hardware §17)."""
from __future__ import annotations

import numpy as np
from pathlib import Path

from sensetwin.sensors.audio.audio_modal import ModalStream


def export_fluid_sound_bubbles(arrivals, path, end_time_s):
    """Export approximate entrainment events for the official offline comparator.

    Positions remain at birth for 0.12 s. These are NOT resolved bubble paths;
    FluidSound's forcing law also differs from the online energy-weighted bank.
    An upright/no-arrival scene emits no file because the native parser requires
    a nonempty trajectory.
    """
    lines = []
    for event in arrivals:
        start = event['time_s']
        end = min(start+.12, end_time_s)
        if event['incident_energy_j'] <= 0 or end <= start:
            continue
        radius = event['radius_m']
        frequency = np.sqrt(3*1.4*101325/998)/(2*np.pi*radius)
        position = ' '.join(f'{x:.9g}' for x in event['position_m'])
        lines.extend([f"Bub {event['particle_id']} {radius:.9g}", f'  Start: N {start:.9g}',
                      f'  {start:.9g} {frequency:.9g} {position}',
                      f'  {end:.9g} {frequency:.9g} {position}', f'  End: C {end:.9g}'])
    target = Path(path)
    if lines:
        target.write_text('\n'.join(lines)+'\n')
    elif target.exists():
        target.unlink()  # Only this tool-owned derived file, when rerunning an empty scene.
    return bool(lines)


class PouringAudio:
    """Shared fixed bubble basis; independent stream state per simulated environment.

    Radii are m, event energies J; output is uncalibrated sqrt(J)-weighted modal
    amplitude. Radius sampling is an explicit entrainment approximation.
    """

    def __init__(self, *, sample_rate=48000, num_envs=1, device="cpu", bins=24):
        self.radii = np.geomspace(.0008, .0032, bins)
        self.frequencies = np.sqrt(3*1.4*101325/998)/(2*np.pi*self.radii)
        omega = 2*np.pi*self.frequencies
        # Linear acoustic radiation + viscous loss; fixed thermal quality factor.
        self.damping = omega**2*self.radii/(2*1497) + 2*8.9e-4/(998*self.radii**2) + omega/(2*30)
        self.stream = ModalStream(self.frequencies, self.damping, sample_rate=sample_rate,
                                  num_envs=num_envs, device=device)

    def gains(self, radius_bins, energies_j):
        ids = np.asarray(radius_bins)
        energies = np.asarray(energies_j, dtype=float)
        if ids.shape != energies.shape or ids.ndim != 1:
            raise ValueError("one radius bin and energy required per arrival")
        if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= len(self.radii)):
            raise ValueError("invalid radius bins")
        if not np.isfinite(energies).all() or np.any(energies < 0):
            raise ValueError("incident energies must be finite and nonnegative")
        return np.bincount(ids, weights=np.sqrt(energies), minlength=len(self.radii)).astype(np.float32)
