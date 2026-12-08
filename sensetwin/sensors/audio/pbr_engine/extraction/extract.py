"""Public extraction entry point."""
from __future__ import annotations

import math
import numpy as np
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .regex import SR
from .evidence_paths import _resolve_verified_driver_path
from ..core.observation import CausalSceneObservation
from .pipeline import _extract_scene
from ..physics.strike import resolve_strike_kinematics


def extract_scene_observation(
    row: dict[str, Any],
    resources: dict[str, Any],
    duration_s: float,
    *,
    audit_geometry: bool = False,
    
) -> CausalSceneObservation:
    """Extract full-timeline causal physical observation & real 3D geometry for any simulation scene row."""
    with ExitStack() as files:
        path = _resolve_verified_driver_path(Path(resources["canonical"]), row)
        driver = files.enter_context(np.load(path, allow_pickle=True))
        obs = _extract_scene(row, resources, duration_s, files, driver,
                             audit_geometry=audit_geometry)
        if obs.events:
            times = np.asarray(driver["times"], dtype=np.float64)
            energies = np.asarray(driver["event_energy_j"], dtype=np.float64) if "event_energy_j" in driver.files else np.zeros_like(times)
            for attr, channels in (
                ("tau_c_s", ("contact_tau_series_s", "contact_tau_s")),
                ("v_impact_m_s", ("v_impact_m_s",)),
            ):
                values = None
                for ch in channels:
                    if ch in driver.files:
                        cand = np.asarray(driver[ch], dtype=np.float64)
                        if cand.shape == times.shape:
                            values = cand
                            break
                if values is None:
                    continue
                # Store ordered queues per rounded sample bin to preserve distinct same-bin packets
                # and match float32/float64 energies with tolerance.
                packets_by_bin: dict[int, list[tuple[float, float]]] = {}
                for t, e, v in zip(times, energies, values):
                    if math.isfinite(t) and math.isfinite(e) and e > 0.0 and math.isfinite(v) and v > 0.0:
                        packets_by_bin.setdefault(int(round(t * SR)), []).append((float(e), float(v)))
                used_idx: dict[int, set[int]] = {}
                # Reserve packets already consumed by pre-populated events so coincident
                # unpopulated events never reuse an already-assigned speed or duration.
                for event in obs.events:
                    cur_val = getattr(event, attr)
                    if cur_val is None:
                        continue
                    b = int(round(event.time_s * SR))
                    cands = packets_by_bin.get(b, ())
                    used = used_idx.setdefault(b, set())
                    best_i = None
                    for idx_p, (pe, pv) in enumerate(cands):
                        if idx_p in used:
                            continue
                        if math.isclose(pe, float(event.energy_j), rel_tol=1e-5, abs_tol=1e-12):
                            if math.isclose(pv, float(cur_val), rel_tol=1e-5, abs_tol=1e-12):
                                best_i = idx_p
                                break
                            if best_i is None:
                                best_i = idx_p
                    if best_i is not None:
                        used.add(best_i)
                for event in obs.events:
                    if getattr(event, attr) is not None:
                        continue
                    b = int(round(event.time_s * SR))
                    cands = packets_by_bin.get(b, ())
                    used = used_idx.setdefault(b, set())
                    for idx_p, (pe, pv) in enumerate(cands):
                        if idx_p in used:
                            continue
                        if math.isclose(pe, float(event.energy_j), rel_tol=1e-5, abs_tol=1e-12):
                            setattr(event, attr, pv)
                            used.add(idx_p)
                            break
        resolve_strike_kinematics(obs)
    return obs

